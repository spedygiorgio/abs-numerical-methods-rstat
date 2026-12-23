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
    double tol = 1e-10;       // violation accepted, for rows of norm 1, relative to 1 + |b_i| + |x|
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

// The dual method.  `xia` must hold no row; on return it holds the rows of result.active.
inline QpResult dual_active_set(XiaAbaffian& xia, const Vector& g, const UnitRows& c, const QpOptions& opt) {
    const std::size_t n = xia.size(), m = c.A.rows;
    const std::size_t limit = opt.max_iter ? opt.max_iter : 50 + 20 * (m + n);
    const double inf = std::numeric_limits<double>::infinity();
    QpResult out;
    out.lambda.assign(m, 0.0);
    std::vector<std::size_t>& held = out.active;
    Vector u, sign(m, 1.0);                 // multipliers of the rows held; -1 for reversed equations
    std::vector<char> in(m, 0);

    out.x = xia.apply(g);                   // unconstrained minimum  -G^{-1} g
    for (double& v : out.x) v = -v;
    Vector& x = out.x;
    auto accepted = [&](std::size_t i) { return opt.tol * (1 + std::fabs(c.b[i]) + max_abs(x)); };

    // Bring constraint p in.  Returns false if the problem has no feasible point.
    auto bring_in = [&](std::size_t p) {
        double up = 0;                      // the multiplier of p, growing from zero
        if (p < c.equalities && c.slack(p, x) > 0) sign[p] = -1.0;
        Vector a(c.A.row(p), c.A.row(p) + n);
        for (double& v : a) v *= sign[p];
        while (out.iterations < limit) {
            ++out.iterations;
            Vector d = xia.apply_JT(a.data());
            const std::size_t k = xia.rank();
            const double part = norm(d.data() + k, n - k);
            const bool dependent = k == n || !(part > opt.dep_tol * norm(d));
            const double s = sign[p] * c.slack(p, x);        // <= 0: how much is missing
            if (dependent && p < c.equalities && std::fabs(s) <= accepted(p)) return true;   // redundant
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
    for (std::size_t i = 0; i < c.equalities && feasible; ++i) feasible = bring_in(i);
    while (feasible && out.iterations < limit) {
        std::size_t worst = m;
        double most = 0;
        for (std::size_t i = c.equalities; i < m; ++i) {
            const double v = in[i] ? 0.0 : c.violation(i, x);
            if (v > most && v > accepted(i)) most = v, worst = i;
        }
        if (worst == m) break;                               // nothing violated: optimal
        feasible = bring_in(worst);
    }
    if (!feasible) {
        out.status = QpResult::Status::Infeasible;
        return out;
    }
    if (out.iterations >= limit) out.status = QpResult::Status::IterationLimit;

    // The final x once more from the explicit formula x = S^T b - H g, free of the errors of the
    // path.  It is kept only if it satisfies the constraints as well.
    Vector bw(held.size());
    for (std::size_t j = 0; j < held.size(); ++j) bw[j] = sign[held[j]] * c.b[held[j]];
    Vector fresh = xia.particular_solution(bw);
    const Vector Hg = xia.apply(g);
    for (std::size_t j = 0; j < n; ++j) fresh[j] -= Hg[j];
    bool good = true;
    for (std::size_t i = 0; i < m && good; ++i) good = c.violation(i, fresh) <= accepted(i);
    if (good) x = fresh;
    for (std::size_t j = 0; j < held.size(); ++j)
        out.lambda[held[j]] = sign[held[j]] * u[j] / c.length[held[j]];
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
