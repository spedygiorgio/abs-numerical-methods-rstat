// quadratic_programming.hpp - strictly convex QUADRATIC PROGRAMS solved with Xia's ABS algorithm.
//
// THE PROBLEM
//      minimise  1/2 x^T G x + g^T x     subject to   a_i^T x  = b_i   (the first `equalities` rows)
//                                                     a_i^T x >= b_i   (the other rows)
//   with G symmetric positive definite.  At the solution there are multipliers lambda with
//      G x + g = A^T lambda,   lambda_i >= 0 and lambda_i (a_i^T x - b_i) = 0 for the inequalities.
//
// ONLY EQUALITIES                                      solve_equality_qp()
//   With J, R of xia.hpp the solution is explicit, NATO94 (9.3)-(9.12):
//      x = S^T b - H g,       lambda = S (G x + g),       S = R^{-1} P^T.
//
// INEQUALITIES                                         solve_qp()
//   The dual active-set method of Goldfarb and Idnani (1983).  It starts from the unconstrained
//   minimum x = -G^{-1} g and brings in one violated constraint at a time.  For a violated
//   constraint with normal n the step is made of two ABS quantities:
//      z = H n            how x moves: along the ABS vector, so the constraints held stay satisfied
//      r = S n            how fast the multipliers of the constraints held decrease
//   If a multiplier reaches zero before the constraint is satisfied, its constraint is REMOVED and
//   the step is computed again.  If z = 0 and no multiplier blocks, the constraints are incompatible.
//   Every step updates the Abaffian by one row, O(n^2) operations.  No feasible point is needed.
//
// MANY PROGRAMS IN SEQUENCE                            class QpSequence
//   When G and A stay the same and only g and b change (control, parametric studies), the constraints active at one
//   solution are a good guess for the next.  J and R of those rows depend neither on g nor on b, so they are still
//   valid, and the point and the multipliers for the new data are explicit:
//      x = S^T b - H g,       lambda = R^{-1} (R^{-T} b + P^T g)
//   While an inequality has a negative multiplier it is REMOVED, O(n^2) operations.  When none is left, x is the
//   solution of the program restricted to the rows held, which is all that the dual method needs to go on from there.
//
// A FEASIBLE POINT                                     find_feasible_point()
//   With G = I and g = -x0 the same method gives the point of the feasible set nearest to x0, or
//   proves that the set is empty: this is Zhang's use (1995) of the Huang algorithm.
#pragma once
#include <limits>
#include <string>

#include "xia.hpp"

namespace absla {

// Rows 0 .. equalities-1 are equations, the others are  a_i^T x >= b_i.  For  a^T x <= b  give -a, -b.
struct LinearConstraints {
    Matrix A;
    Vector b;
    std::size_t equalities = 0;
};

struct QpOptions {
    double tol = 1e-10;       // violation accepted, for rows of norm 1, relative to |b_i| + |x|
    double dep_tol = 1e-10;   // dependence test of the ABS steps
    std::size_t max_iter = 0; // 0 = 50 + 20 (rows + n)
};

struct QpResult {
    enum class Status { Optimal, Infeasible, NotPositiveDefinite, IterationLimit };
    Status status = Status::Optimal;
    Vector x;
    Vector lambda;                          // one multiplier per row, zero for the inactive ones
    std::vector<std::size_t> active;        // rows held at the end
    std::size_t iterations = 0;             // steps, full or partial
    std::size_t removals = 0;               // constraints removed on the way
    bool ok() const { return status == Status::Optimal; }
};

namespace detail {

// The constraints with rows of norm 1, so that violations can be compared with each other.
struct UnitRows {
    Matrix A;
    Vector b, length;
    std::size_t equalities;
    UnitRows(const LinearConstraints& c, std::size_t n)
        : A(c.A), b(c.b), length(c.A.rows, 1.0), equalities(c.equalities) {
        if ((A.rows && A.cols != n) || b.size() != A.rows || equalities > A.rows)
            throw std::invalid_argument("absla: LinearConstraints with inconsistent sizes");
        for (std::size_t i = 0; i < A.rows; ++i) {
            const double l = norm(A.row(i), n);
            if (l == 0) continue;           // a zero row stays: it is either trivial or impossible
            length[i] = l;
            for (std::size_t j = 0; j < n; ++j) A(i, j) /= l;
            b[i] /= l;
        }
    }
    double slack(std::size_t i, const Vector& x) const { return dot(A.row(i), x.data(), A.cols) - b[i]; }
    // All of them together: A x - b.
    Vector slacks(const Vector& x) const {
        Vector s(A.rows);
        for (std::size_t i = 0; i < A.rows; ++i) s[i] = -b[i];
        add_product(1.0, A.data.data(), A.rows, A.cols, A.cols, x.data(), s.data());
        return s;
    }
    // The violation (>= 0) of row i.
    double violation(std::size_t i, const Vector& x) const {
        const double s = slack(i, x);
        return i < equalities ? std::fabs(s) : std::max(0.0, -s);
    }
};

inline double max_abs(const Vector& v) {
    double m = 0;
    for (double t : v) m = std::max(m, std::fabs(t));
    return m;
}

// The violation that rounding errors alone can cause, relative to the largest point met on the way: x is a sum of
// terms of that size, also when it ends near zero.
constexpr double kPathRounding = 64 * std::numeric_limits<double>::epsilon();

// The rows held by a XiaAbaffian between two calls of dual_active_set, in its order.  A row can be held reversed.
struct SignedRows {
    std::vector<std::size_t> rows;
    Vector sign;                            // one per row of the constraints, 1 or -1
};

// The dual method.  `xia` must hold the rows of `start`, none if it is null; on return it holds the rows of
// result.active, and `start` is updated.
inline QpResult dual_active_set(XiaAbaffian& xia, const Vector& g, const UnitRows& c, const QpOptions& opt,
                                SignedRows* start = nullptr) {
    const std::size_t n = xia.size(), m = c.A.rows;
    const std::size_t limit = opt.max_iter ? opt.max_iter : 50 + 20 * (m + n);
    const double inf = std::numeric_limits<double>::infinity();
    QpResult out;
    out.lambda.assign(m, 0.0);
    std::vector<std::size_t>& held = out.active;
    Vector u, sign(m, 1.0);                 // multipliers of the rows held; -1 for reversed equations
    std::vector<char> in(m, 0);
    if (start && !start->rows.empty()) {
        held = start->rows;
        sign = start->sign;
        for (std::size_t i : held) in[i] = 1;
    }
    Vector& x = out.x;
    double reach = 0;                       // largest |x_j| met so far
    // Every term is proportional to the data: multiplying b and g by a number does not change the answer.  A
    // constant here (it was 1) would accept any violation when the data are very small.
    // `size` is max |x_j|: the caller computes it once for many rows.
    auto accepted = [&](std::size_t i, double size) {
        return opt.tol * (std::fabs(c.b[i]) + size) + kPathRounding * reach;
    };

    // x once more from the explicit formula  x = S^T b - H g, without the errors of the path, which are relative
    // to `reach`.  Then one correction S^T (b - A x) puts it back on the rows held.  `Jg` is J^T g for these rows.
    auto explicit_point = [&](Vector& y, const Vector& Jg) {
        Vector bw(held.size());
        for (std::size_t j = 0; j < held.size(); ++j) bw[j] = sign[held[j]] * c.b[held[j]];
        y = xia.particular_solution(bw);
        Vector free = Jg;
        std::fill(free.begin(), free.begin() + static_cast<std::ptrdiff_t>(held.size()), 0.0);
        const Vector Hg = xia.apply_J(free);
        const double size = std::max(max_abs(y), max_abs(Hg));
        for (std::size_t j = 0; j < n; ++j) y[j] -= Hg[j];
        for (std::size_t j = 0; j < held.size(); ++j) bw[j] = -sign[held[j]] * c.slack(held[j], y);
        const Vector correction = xia.particular_solution(bw);
        for (std::size_t j = 0; j < n; ++j) y[j] += correction[j];
        return size;                        // the size of the terms summed
    };
    bool fresh_point = false;               // x comes from the explicit formula, and no step was made since
    if (held.empty()) {
        x = xia.apply(g);                   // unconstrained minimum  -G^{-1} g
        for (double& v : x) v = -v;
        reach = max_abs(x);
    } else {
        // Multipliers of the rows held for the new g and b; the inequalities that no longer push are removed.
        Vector Jg;
        for (;;) {
            Vector bw(held.size());
            for (std::size_t j = 0; j < held.size(); ++j) bw[j] = sign[held[j]] * c.b[held[j]];
            const Vector y = xia.solve_RT(bw);
            Jg = xia.apply_JT(g.data());
            Vector d(Jg.begin(), Jg.begin() + static_cast<std::ptrdiff_t>(held.size()));
            for (std::size_t j = 0; j < held.size(); ++j) d[j] += y[j];
            u = xia.solve_R(d.data());
            std::size_t drop = held.size();
            double least = 0;
            for (std::size_t j = 0; j < held.size(); ++j)
                if (held[j] >= c.equalities && u[j] < least) least = u[j], drop = j;
            if (drop == held.size()) break;
            in[held[drop]] = 0;
            xia.remove_row(drop);
            held.erase(held.begin() + static_cast<std::ptrdiff_t>(drop));
            ++out.iterations;
            ++out.removals;
        }
        const double size = explicit_point(x, Jg);
        reach = std::max(size, max_abs(x));
        fresh_point = true;
    }
    // The path may pass far from the solution, above all when G is ill conditioned.  Then its rounding errors are
    // large for the point reached, and a constraint satisfied exactly would look violated, or the opposite.
    auto forget_path = [&] {
        if (!(reach > 100 * max_abs(x))) return;
        Vector y;
        const double size = explicit_point(y, xia.apply_JT(g.data()));
        if (std::isfinite(size) && size < reach) x = y, reach = std::max(size, max_abs(x));
    };

    // Bring constraint p in.  Returns false if the problem has no feasible point.
    auto bring_in = [&](std::size_t p) {
        fresh_point = false;
        double up = 0;                      // the multiplier of p, growing from zero
        sign[p] = p < c.equalities && c.slack(p, x) > 0 ? -1.0 : 1.0;
        Vector a(c.A.row(p), c.A.row(p) + n);
        for (double& v : a) v *= sign[p];
        while (out.iterations < limit) {
            ++out.iterations;
            Vector d = xia.apply_JT(a.data());
            const std::size_t k = xia.rank();
            const double part = norm(d.data() + k, n - k);
            const bool dependent = k == n || !(part > opt.dep_tol * norm(d));
            const double s = sign[p] * c.slack(p, x);        // <= 0: how much is missing
            if (dependent && p < c.equalities && std::fabs(s) <= accepted(p, max_abs(x))) return true;   // redundant
            const Vector r = xia.solve_R(d.data());          // r = S a
            // t1: the first multiplier (of an inequality) that would become negative.
            double t1 = inf, rmax = 1;
            std::size_t drop = 0;
            for (double v : r) rmax = std::max(rmax, std::fabs(v));
            for (std::size_t j = 0; j < k; ++j)
                if (held[j] >= c.equalities && r[j] > 1e-13 * rmax && u[j] / r[j] < t1) t1 = u[j] / r[j], drop = j;
            // t2: the step that satisfies p exactly;  a^T z = a^T H a = part^2.
            const double t2 = dependent ? inf : std::max(0.0, -s) / (part * part);
            const double t = std::min(t1, t2);
            if (t == inf) return false;
            if (!dependent) {
                std::fill(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k), 0.0);
                const Vector z = xia.apply_J(d);             // z = H a, the ABS vector
                for (std::size_t j = 0; j < n; ++j) x[j] += t * z[j];
                reach = std::max(reach, max_abs(x));
            }
            for (std::size_t j = 0; j < k; ++j) u[j] -= t * r[j];
            up += t;
            if (t2 <= t1) {                                  // p satisfied: it joins the rows held
                if (!xia.add_row(a, opt.dep_tol)) return true;   // not reached: same test as above
                held.push_back(p);
                u.push_back(up);
                in[p] = 1;
                return true;
            }
            in[held[drop]] = 0;                              // partial step: a multiplier is now zero
            xia.remove_row(drop);
            held.erase(held.begin() + static_cast<std::ptrdiff_t>(drop));
            u.erase(u.begin() + static_cast<std::ptrdiff_t>(drop));
            ++out.removals;
        }
        return true;
    };

    bool feasible = true;
    for (std::size_t i = 0; i < c.equalities && feasible; ++i)
        if (!in[i]) feasible = bring_in(i), forget_path();
    while (feasible && out.iterations < limit) {
        std::size_t worst = m;
        double most = 0;
        const Vector slack = c.slacks(x);
        const double size = max_abs(x);
        for (std::size_t i = c.equalities; i < m; ++i) {
            const double v = in[i] ? 0.0 : -slack[i];
            if (v > most && v > accepted(i, size)) most = v, worst = i;
        }
        if (worst == m) break;                               // nothing violated: optimal
        feasible = bring_in(worst);
        forget_path();
    }
    if (start) start->rows = held, start->sign = sign;
    if (!feasible) {
        out.status = QpResult::Status::Infeasible;
        return out;
    }
    if (out.iterations >= limit) out.status = QpResult::Status::IterationLimit;

    // The final x from the explicit formula too.  It is kept only if it satisfies the constraints as well.
    Vector fresh;
    bool good = !fresh_point;               // false: there is nothing to improve
    if (good) explicit_point(fresh, xia.apply_JT(g.data()));
    if (good) {
        const Vector slack = c.slacks(fresh);
        const double size = max_abs(x);     // the same for all the rows
        for (std::size_t i = 0; i < m && good; ++i)
            good = (i < c.equalities ? std::fabs(slack[i]) : -slack[i]) <= accepted(i, size);
    }
    if (good) x = fresh;
    for (std::size_t j = 0; j < held.size(); ++j) {
        const std::size_t i = held[j];                       // rounding can leave -1e-16 instead of zero
        out.lambda[i] = (i < c.equalities ? sign[i] * u[j] : std::max(u[j], 0.0)) / c.length[i];
    }
    return out;
}
}  // namespace detail

inline QpResult solve_qp(const Matrix& G, const Vector& g, const LinearConstraints& constraints,
                         const QpOptions& opt = {}) {
    const detail::UnitRows c(constraints, g.size());
    try {
        XiaAbaffian xia(G);
        if (xia.size() != g.size()) throw std::invalid_argument("absla::solve_qp: size of g != size of G");
        return detail::dual_active_set(xia, g, c, opt);
    } catch (const std::domain_error&) {
        QpResult bad;
        bad.status = QpResult::Status::NotPositiveDefinite;
        return bad;
    }
}

// Programs with the same G and the same rows of A, solved one after the other with different g and b.  Each one starts
// from the constraints active at the solution before.  The answers are those of solve_qp, up to rounding.
//
//      QpSequence q(G, constraints);              // the matrix and the rows; constraints.b is the first b
//      QpResult r = q.solve(g);                   // with the b in use
//      r = q.solve(g2, b2);                       // new g and new right-hand sides
//
// result.iterations counts the removals made at the start too.  The object is not for use by two threads at once.
class QpSequence {
public:
    // Throws std::domain_error if G is not positive definite.
    QpSequence(const Matrix& G, const LinearConstraints& constraints, const QpOptions& opt = {})
        : rows_(constraints, G.rows), opt_(opt), clean_(G), xia_(clean_) {}

    std::size_t size() const { return clean_.size(); }
    std::size_t rows() const { return rows_.b.size(); }
    // The rows from which the next program starts.
    const std::vector<std::size_t>& active() const { return held_.rows; }
    // Forget them: the next program is solved from scratch, with the factorisation of G kept.
    void restart() {
        xia_ = clean_;
        held_.rows.clear();
        changes_ = 0;
    }

    QpResult solve(const Vector& g, const Vector& b) {
        if (b.size() != rows()) throw std::invalid_argument("absla::QpSequence: size of b != number of constraints");
        for (std::size_t i = 0; i < b.size(); ++i) rows_.b[i] = b[i] / rows_.length[i];
        return solve(g);
    }
    QpResult solve(const Vector& g) {
        if (g.size() != size()) throw std::invalid_argument("absla::QpSequence: size of g != size of G");
        // Every row added or removed leaves a rounding error in J and R (about 1e-14 in all after 10,000 changes, n = 20):
        // now and then they are made again.  An exception in the last call (no memory) can have left them half changed.
        if (interrupted_ || changes_ > kChanges) restart();
        interrupted_ = true;
        const bool warm = !held_.rows.empty();
        QpResult r = detail::dual_active_set(xia_, g, rows_, opt_, &held_);
        changes_ += r.iterations;
        if (warm && !(r.ok() && std::isfinite(detail::max_abs(r.x)))) {
            // "No solution" and failures are believed only without the past.
            const std::size_t before = r.iterations;
            restart();
            r = detail::dual_active_set(xia_, g, rows_, opt_, &held_);
            changes_ = r.iterations;
            r.iterations += before;
        }
        // After a failure the rows held say nothing about the next program.
        if (!(r.ok() && std::isfinite(detail::max_abs(r.x)))) restart();
        interrupted_ = false;
        return r;
    }

private:
    static constexpr std::size_t kChanges = 10000;
    detail::UnitRows rows_;
    QpOptions opt_;
    XiaAbaffian clean_, xia_;               // without rows, and with the rows of held_
    detail::SignedRows held_;
    std::size_t changes_ = 0;               // since the last restart
    bool interrupted_ = false;
};

// Equality constraints only, by the explicit formulas of the chapter.  Redundant rows are skipped.
inline QpResult solve_equality_qp(const Matrix& G, const Vector& g, const Matrix& A, const Vector& b,
                                  const QpOptions& opt = {}) {
    return solve_qp(G, g, LinearConstraints{A, b, A.rows}, opt);
}

// The point satisfying the constraints that is nearest to x0 (status Infeasible if there is none).
inline QpResult find_feasible_point(const LinearConstraints& constraints, const Vector& x0,
                                    const QpOptions& opt = {}) {
    const detail::UnitRows c(constraints, x0.size());
    XiaAbaffian huang(x0.size());                            // G = I
    Vector g(x0);
    for (double& v : g) v = -v;
    return detail::dual_active_set(huang, g, c, opt);
}

}  // namespace absla
