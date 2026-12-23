// linear_inequalities.hpp - a point that satisfies  A x = b  and  C x <= d,  or a PROOF that none exists.
//
// THE PROBLEM
//   Any number of equations and inequalities, of any rank:   A x = b,   C x <= d.
//
// STAGE I (ABS)
//   Solve A x = b with an ABS method.  Its solutions are  x = x1 + Z q  with q free, where the columns
//   of Z are the nonzero columns of H^T, H the final Abaffian (here the implicit LX).  Substituting,
//   only inequalities in the n - rank(A) unknowns q are left:   G q + e <= 0,  G = C Z,  e = C x1 - d.
//
// STAGE II (minimise the largest violation)
//        f(q) = max_i ( g_i^T q + e_i ).                                                      (2.3)
//   The system has a solution exactly when f(q) <= 0 for some q.  f is convex, piecewise linear and has
//   kinks where the maximum is reached by several rows, the ACTIVE ones.  At a minimum some
//   combination of active gradients vanishes:  sum lambda_i g_i = 0,  lambda >= 0,  sum lambda_i = 1.
//   If f > 0 there, those lambda prove that the system is impossible (see CERTIFICATE).
//
//   Two ways to do stage II are given:
//
//   Active set (default).  Minimise over all q at once with an active-set method (detail::MinimaxSolver),
//   the ABS way: the steepest descent direction is projected with a Huang Abaffian built on the active
//   rows, and every step adds or removes one row.  It ends after finitely many steps.
//
//   ParallelBlocks, the ABS-MPVT method of Pang, Spedicato, Xia and Wang.  One iteration:
//     1. "parallelization": p independent small problems  min_y f(q + T_l y),  l = 1..p,  each with
//        its own few directions, the columns of T_l; they can run on p processors;
//     2. "synchronization": minimise f over the combinations of q and of the p steps found.
//
// WHAT WAS WRONG IN THE PUBLISHED STOPPING RULE, AND WHAT IS DONE HERE
//   The paper stops when q is a minimum along ONE of the blocks, and if f(q) > 0 it declares the system
//   impossible (steps SB.2 and SC).  With blocks of coordinates this can be false, because f has kinks:
//            2 q1 - q2 <= -1,   -q1 + 2 q2 <= -1       has the solution (-1,-1),
//   but at q = 0 no move along q1 alone or q2 alone reduces f.  Lemma 4.2 of the paper excludes this by
//   assuming, in Lemma 4.1, that the subgradient lies in the span of T_l; the algorithm never asks for
//   it.  We make it true and then verify the answer:
//     * the first block is spanned by the gradients of the most violated rows, all the active ones
//       included.  Then a minimum along that block is a minimum of f (proof in docs/LINEAR_INEQUALITIES.md);
//       the other blocks are the coordinates, divided in groups;
//     * "impossible" is never declared from a block.  When an iteration makes little progress the
//       active-set method continues from the point reached, and only its certificate counts.
//
// CERTIFICATE (Farkas)
//   When the answer is Infeasible the result contains y and lambda >= 0 with
//            A^T y + C^T lambda = 0      and      b^T y + d^T lambda < 0.
//   Multiply the equations by y, the inequalities by lambda and add: any solution x would give
//   0 = (A^T y + C^T lambda)^T x <= b^T y + d^T lambda < 0.  So the reader can check the answer without
//   trusting the program.  y comes from the ABS factors: A P = L gives a triangular system.
//
// SOURCES
//   Pang, Spedicato, Xia, Wang, "A method for solving the system of linear equations and linear
//   inequalities", Math. Comput. Modelling 46 (2007) 823-836 [MCM07]; formula numbers are the paper's.
//   The paper leaves open how to solve the small problems and how to choose T_l, and has no numerical
//   experiments.  The active-set solver, the first block, the switch and the certificate are ours.
#pragma once
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "implicit_lx.hpp"
#include "level2.hpp"

namespace absla {

struct InequalityOptions {
    enum class StageTwo { ActiveSet, ParallelBlocks };
    StageTwo stage_two = StageTwo::ActiveSet;
    // Violation accepted, for rows of norm 1, relative to |right-hand side| + |x|.
    double tol = 1e-10;
    double dep_tol = 1e-10;             // dependence test of the ABS steps
    std::size_t max_steps = 0;          // active-set steps of one minimisation; 0 = 200 + 20 (rows + n)
    // Only for ParallelBlocks:
    std::size_t blocks = 4;             // p, the number of small problems per iteration
    std::size_t max_outer = 50;         // iterations before the active-set method takes over
    double min_progress = 0.05;         // it also takes over when f decreases by less than this fraction
};

struct InequalityResult {
    // Undecided: the step limit was reached, or the certificate is spoiled by rounding errors.
    enum class Status { Feasible, Infeasible, Undecided };
    Status status = Status::Undecided;
    Vector x;                           // the solution if Feasible, otherwise the last point
    double violation = 0;               // largest violation at x, rows scaled to norm 1

    // If Infeasible: the certificate, scaled so that b^T y + d^T lambda = -1.
    Vector y, lambda;
    // Its rounding error |A^T y + C^T lambda|.  With an error e the certificate still proves that every
    // solution, if there is one, has norm at least 1/e.
    double certificate_error = 0;

    std::size_t steps = 0;              // active-set steps, all minimisations together
    std::size_t outer = 0;              // iterations of ParallelBlocks
    bool finished_by_active_set = false;   // ParallelBlocks only: the active-set method was needed
    bool ok() const { return status == Status::Feasible; }
};

namespace detail {

// ---------------------------------------------------------------------------------------------
// The Huang Abaffian of a set of rows that changes by one row at a time.
//   Q: orthonormal rows (the normalised Huang search vectors);  T: upper triangular, k x k, with
//   (row j held) = sum_i T(i,j) Q_i.   The Abaffian is H = I - Q^T Q, never formed.
// ---------------------------------------------------------------------------------------------
class HuangRows {
public:
    explicit HuangRows(std::size_t n) : n_(n), Q_(n, n), T_(n, n), c_(n), w_(n) {}
    std::size_t size() const { return k_; }
    void clear() { k_ = 0; }

    // v <- H v, and c = Q v (the coefficients removed).  Applied twice: H^2 = H, and the second time
    // removes the rounding errors of the first ("reprojection").
    void project(Vector& v, Vector& c) const {
        c.assign(k_, 0.0);
        Vector f(k_);
        for (int pass = 0; pass < 2; ++pass) {
            std::fill(f.begin(), f.end(), 0.0);
            add_product(1.0, Q_.data.data(), k_, n_, n_, v.data(), f.data());
            add_product_T(-1.0, Q_.data.data(), k_, n_, n_, f.data(), v.data());
            for (std::size_t i = 0; i < k_; ++i) c[i] += f[i];
        }
    }
    // One Huang step with row a.  False (nothing done) if a depends on the rows held.
    bool add(const double* a, double dep_tol) {
        if (k_ == n_) return false;
        w_.assign(a, a + n_);
        project(w_, c_);
        const double l = norm(w_);
        if (!(l > dep_tol * norm(a, n_))) return false;
        for (std::size_t i = 0; i < k_; ++i) T_(i, k_) = c_[i], T_(k_, i) = 0;
        T_(k_, k_) = l;
        for (std::size_t j = 0; j < n_; ++j) Q_(k_, j) = w_[j] / l;
        ++k_;
        return true;
    }
    // Remove row r.  Column r leaves T; plane rotations of the rows of T and Q make T triangular again.
    void remove(std::size_t r) {
        for (std::size_t j = r; j + 1 < k_; ++j) {
            for (std::size_t i = 0; i <= j + 1; ++i) T_(i, j) = T_(i, j + 1);
            const double a = T_(j, j), b = T_(j + 1, j), h = std::hypot(a, b);
            T_(j, j) = h;
            T_(j + 1, j) = 0;
            const double cs = a / h, sn = b / h;          // h > 0: b is an old diagonal entry
            for (std::size_t t = j + 2; t < k_; ++t) {     // columns still to be shifted
                const double p = T_(j, t), q = T_(j + 1, t);
                T_(j, t) = cs * p + sn * q;
                T_(j + 1, t) = cs * q - sn * p;
            }
            double *qa = Q_.row(j), *qb = Q_.row(j + 1);
            for (std::size_t t = 0; t < n_; ++t) {
                const double p = qa[t], q = qb[t];
                qa[t] = cs * p + sn * q;
                qb[t] = cs * q - sn * p;
            }
        }
        --k_;
    }
    // The mu with  sum_j mu_j (row j) = Q^T c :  back substitution with T.
    Vector combination(Vector c) const {
        for (std::size_t i = k_; i-- > 0;) {
            for (std::size_t j = i + 1; j < k_; ++j) c[i] -= T_(i, j) * c[j];
            c[i] /= T_(i, i);
        }
        return c;
    }

private:
    std::size_t n_, k_ = 0;
    Matrix Q_, T_;
    Vector c_, w_;
};

struct MinimaxResult {
    enum class Status { Reached, Minimum, StepLimit };   // Reached: f <= 0;  Minimum: f > 0 is the minimum
    Status status = Status::StepLimit;
    Vector y;                           // displacement from the starting point
    double value = 0;                   // f there
    std::vector<std::size_t> active;    // rows that attain the maximum, with their weights:
    Vector weight;                      //   sum weight = 1, weight >= 0, sum weight_i g_i = 0
    std::size_t steps = 0;
};

// ---------------------------------------------------------------------------------------------
// Minimise  f(y) = max_i ( g_i^T y + value_i )  from y = 0, stopping as soon as f <= 0.
//
// It is the linear program  min t  subject to  g_i^T y - t <= -value_i  in the d+1 unknowns (y, t), and
// this is a primal active-set method for it.  The rows held have normals (g_i, -1).  One step:
//   * direction  w = -H (0,...,0,1):  the steepest way to lower t that keeps the rows held at the
//     maximum.  All of them decrease together, at speed w_t = -|w|^2;
//   * w != 0:  advance until another row reaches the maximum; that row is added;
//   * w  = 0:  then (0,..,0,-1) = sum mu_i (g_i, -1), i.e. sum mu_i g_i = 0, sum mu_i = 1.  If all
//     mu_i >= 0 this is the minimum.  Otherwise a row with mu_i < 0 is removed and f can go down again.
// Steps of length zero (more rows than needed at the same point) could repeat for ever; after some
// of them Bland's rule, "take the lowest index", is used until f decreases.
// ---------------------------------------------------------------------------------------------
inline MinimaxResult minimize_max(const Matrix& G, Vector value, std::size_t max_steps) {
    const std::size_t m = G.rows, d = G.cols;
    const double tiny = 1e-11, inf = std::numeric_limits<double>::infinity();
    MinimaxResult out;
    out.y.assign(d, 0.0);
    const Vector start = value;
    HuangRows held(d + 1);
    std::vector<char> in(m, 0);
    Vector row(d + 1), w, c, slope(m);
    // Largest entry of each row: slopes are compared with it, so that rounding errors do not count.
    Vector size(m, 1.0);
    for (std::size_t i = 0; i < m; ++i) size[i] += norm(G.row(i), d);

    auto add = [&](std::size_t i) {
        std::copy(G.row(i), G.row(i) + d, row.begin());
        row[d] = -1;
        if (!held.add(row.data(), tiny)) return false;
        out.active.push_back(i);
        in[i] = 1;
        return true;
    };
    std::size_t top = static_cast<std::size_t>(std::max_element(value.begin(), value.end()) - value.begin());
    out.value = value[top];
    if (out.value <= 0) {
        out.status = MinimaxResult::Status::Reached;
        return out;
    }
    add(top);

    std::size_t idle = 0;                                    // consecutive steps of length zero
    while (out.steps < max_steps) {
        ++out.steps;
        const bool bland = idle > 10 + d;
        w.assign(d + 1, 0.0);
        w[d] = -1;
        held.project(w, c);
        const double speed = dot(w, w);                      // also equal to -w_t
        if (std::sqrt(speed) <= tiny) {
            // (0,..,0,-1) is a combination of the rows held: the multipliers decide.
            const Vector mu = held.combination(c);
            double largest = 0;
            for (double v : mu) largest = std::max(largest, std::fabs(v));
            std::size_t drop = mu.size();
            for (std::size_t j = 0; j < mu.size(); ++j) {
                if (mu[j] >= -1e-12 * largest) continue;
                if (drop == mu.size() || (bland ? out.active[j] < out.active[drop] : mu[j] < mu[drop])) drop = j;
            }
            if (drop == mu.size()) {
                out.status = MinimaxResult::Status::Minimum;
                out.weight = mu;
                for (double& v : out.weight) v = std::max(v, 0.0);
                return out;
            }
            held.remove(drop);
            in[out.active[drop]] = 0;
            out.active.erase(out.active.begin() + static_cast<std::ptrdiff_t>(drop));
            continue;
        }
        // How far can we go?  Row i decreases at speed -(g_i^T w_y), the maximum at `speed`.
        double step = inf;
        std::fill(slope.begin(), slope.end(), 0.0);
        add_product(1.0, G.data.data(), m, d, d, w.data(), slope.data());
        for (std::size_t i = 0; i < m; ++i) {
            const double gain = slope[i] + speed;            // > 0: row i catches up with the maximum
            if (in[i] || gain <= tiny * size[i] * std::sqrt(speed)) continue;
            step = std::min(step, std::max(0.0, out.value - value[i]) / gain);
        }
        std::size_t next = m;
        if (step == inf) {
            step = 2 * out.value / speed;                    // f is unbounded below: go as far below 0 as we are above
        } else {
            // Among the rows met (almost) first take the one with the largest gain: better conditioned.
            const double limit = step + 1e-13 * (out.value / speed);
            double best = 0;
            for (std::size_t i = 0; i < m; ++i) {
                const double gain = slope[i] + speed;
                if (in[i] || gain <= tiny * size[i] * std::sqrt(speed)) continue;
                if (std::max(0.0, out.value - value[i]) / gain > limit) continue;
                if (bland) { next = i; break; }
                if (gain > best) best = gain, next = i;
            }
        }
        for (std::size_t j = 0; j < d; ++j) out.y[j] += step * w[j];
        // The values are computed again from y now and then, against the accumulation of errors.
        if (out.steps % 32 == 0) {
            value = start;
            add_product(1.0, G.data.data(), m, d, d, out.y.data(), value.data());
        } else
            for (std::size_t i = 0; i < m; ++i) value[i] += step * slope[i];
        const double before = out.value;
        out.value = *std::max_element(value.begin(), value.end());
        idle = before - out.value > 1e-14 * std::fabs(before) ? 0 : idle + 1;
        if (out.value <= 0) {
            out.status = MinimaxResult::Status::Reached;
            return out;
        }
        if (next < m && !add(next)) return out;              // not reached in practice: gain > 0 means independent
    }
    return out;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------
// Find x with  A x = b,  C x <= d.   A may have no rows (then pass Matrix(0, n) and {}), and so may C.
// ---------------------------------------------------------------------------------------------
inline InequalityResult solve_linear_inequalities(const Matrix& A, const Vector& b, const Matrix& C,
                                                  const Vector& d, const InequalityOptions& opt = {}) {
    using Status = InequalityResult::Status;
    using detail::HuangRows;
    using detail::MinimaxResult;
    using detail::minimize_max;
    const std::size_t m = A.rows, k = C.rows, n = std::max(A.cols, C.cols);
    if ((m && A.cols != n) || (k && C.cols != n) || b.size() != m || d.size() != k)
        throw std::invalid_argument("absla::solve_linear_inequalities: inconsistent sizes");
    InequalityResult out;


    // ---- Stage I: the general solution of A x = b ---------------------------------------------------
    ImplicitOptions lx_opt;
    lx_opt.dep_tol = opt.dep_tol;
    lx_opt.factors = lx_opt.null_space = true;
    Matrix Aw = A;
    Aw.cols = n;                                             // also right when A has no rows at all
    const ImplicitResult lx = solve_implicit(Aw, b, lx_opt);
    const Matrix& Z = lx.Z;
    const std::size_t free = Z.cols;

    // The y (zero on the skipped rows) with  A^T y = v,  for v in the span of the executed rows:
    // P^T A_rows^T = L^T is upper triangular, so  L^T y = P^T v.
    auto solve_transposed = [&](const Vector& v) {
        Vector t(lx.rank, 0.0), y(m, 0.0);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t u = 0; u < lx.rank; ++u) t[u] += lx.P(j, u) * v[j];
        for (std::size_t u = lx.rank; u-- > 0;) {
            for (std::size_t s = u + 1; s < lx.rank; ++s) t[u] -= lx.L(s, u) * t[s];
            t[u] /= lx.L(u, u);
            y[lx.rows[u]] = t[u];
        }
        return y;
    };
    // Is v a combination of the executed rows?  Judged on each unknown separately, on the original data.
    auto in_row_space = [&](const Vector& v) {
        const Vector y = solve_transposed(v);
        // The entries of y that should be zero are rounding errors of the largest one (for rows of norm 1).  An
        // unknown that appears only in those rows must be compared with the largest one, not with the errors.
        Vector sum = v, terms(n), row(m);
        double most = 0;
        for (std::size_t i = 0; i < m; ++i) row[i] = norm(Aw.row(i), n), most = std::max(most, std::fabs(y[i]) * row[i]);
        for (std::size_t j = 0; j < n; ++j) terms[j] = std::fabs(v[j]);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n && row[i] > 0; ++j)
                sum[j] -= y[i] * Aw(i, j), terms[j] += most / row[i] * std::fabs(Aw(i, j));
        for (std::size_t j = 0; j < n; ++j)
            if (!(std::fabs(sum[j]) <= opt.dep_tol * terms[j])) return false;
        return true;
    };
    // Complete a certificate: scale it so that b^T y + d^T lambda = -1, check it, set the status.
    auto finish_certificate = [&]() {
        const double value = dot(b, out.y) + dot(d, out.lambda);
        const double s = 1 / std::fabs(value);
        for (double& v : out.y) v *= s;
        for (double& v : out.lambda) v *= s;
        // Check it on the original data: a wrong "impossible" is the worst answer we could give.
        Vector sum(n, 0.0), terms(n, 0.0);
        auto take = [&](const double* row, double w) {
            for (std::size_t j = 0; j < n && w != 0; ++j) sum[j] += w * row[j], terms[j] += std::fabs(w * row[j]);
        };
        for (std::size_t i = 0; i < m; ++i) take(Aw.row(i), out.y[i]);
        for (std::size_t i = 0; i < k; ++i) take(C.row(i), out.lambda[i]);
        out.certificate_error = norm(sum);
        // An error e leaves room for solutions of norm 1/e: they must be far larger than the points met here.
        const double size = std::max(norm(lx.x), norm(out.x));
        if (out.certificate_error <= 1e-9 * norm(terms) && out.certificate_error * size <= 1e-6) out.status = Status::Infeasible;
    };
    out.lambda.assign(k, 0.0);
    if (!lx.compatible) {
        // Row f is a combination of the previous rows, its right-hand side is not: a_f = sum y_i a_i.
        const std::size_t f = lx.failed_row;
        out.y = solve_transposed(Vector(Aw.row(f), Aw.row(f) + n));
        for (double& v : out.y) v = -v;
        out.y[f] = 1;
        if (dot(b, out.y) > 0)
            for (double& v : out.y) v = -v;
        finish_certificate();
        out.x = lx.x;
        out.violation = std::fabs(dot(Aw.row(f), lx.x.data(), n) - b[f]) / std::max(norm(Aw.row(f), n), 1e-300);
        return out;
    }
    const Vector& x1 = lx.x;

    // ---- The inequalities in the unknowns q:  G q + e <= 0,  rows scaled to norm 1 -------------------
    Vector length(k);                                        // norm of the original row
    for (std::size_t i = 0; i < k; ++i) length[i] = norm(C.row(i), n);
    auto largest = [](const Vector& v) {
        double s = 0;
        for (double t : v) s = std::max(s, std::fabs(t));
        return s;
    };
    const double x1max = largest(x1);
    // Violation of inequality i at x (rows of norm 1), and how much of it is accepted.
    auto violation = [&](std::size_t i, const Vector& x) {
        return (dot(C.row(i), x.data(), n) - d[i]) / (length[i] > 0 ? length[i] : 1.0);
    };
    // Proportional to the data, as in quadratic_programming.hpp.  The second term is the rounding error of x, which
    // is computed as x1 + Z q and may be much smaller than x1.
    auto accepted = [&](std::size_t i, double xmax) {
        return opt.tol * (std::fabs(d[i]) / (length[i] > 0 ? length[i] : 1.0) + xmax) +
               64 * std::numeric_limits<double>::epsilon() * std::max(xmax, x1max);
    };

    std::vector<std::size_t> rows;                           // the inequalities that depend on q
    Vector scale;                                            // norm of their reduced gradients
    Matrix G(k, free);
    Vector e;
    const double zmax = largest(Z.data);
    Vector zrow(n, 0.0);                                     // norms of the rows of Z
    for (std::size_t j = 0; j < n && free; ++j) zrow[j] = norm(Z.row(j), free);
    for (std::size_t i = 0; i < k; ++i) {
        double* g = free ? G.row(rows.size()) : nullptr;
        std::fill(g, g + free, 0.0);                         // a row skipped below leaves rounding errors here
        double terms = 0;                                    // size of what is summed in Z^T c_i
        for (std::size_t j = 0; j < n; ++j) terms = std::max(terms, std::fabs(C(i, j)) * zrow[j]);
        // Rows with few unknowns, as the bounds x_j >= 0, use few rows of Z.
        std::size_t used = 0;
        for (std::size_t j = 0; j < n; ++j) used += C(i, j) != 0;
        if (4 * used > n) detail::add_product_T(1.0, Z.data.data(), n, free, free, C.row(i), g);
        else
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t t = 0; t < free && C(i, j) != 0; ++t) g[t] += C(i, j) * Z(j, t);
        const double l = free ? norm(g, free) : 0.0;
        // The entries of Z that should be zero are rounding errors, and `terms` does not see it when c_i has only
        // such unknowns: a very small g is examined again.
        const bool suspect = l <= 1e-8 * norm(C.row(i), n) * zmax;
        if (l <= opt.dep_tol * terms || l == 0 || (suspect && in_row_space(Vector(C.row(i), C.row(i) + n)))) {
            // H c_i = 0: the equations fix the value of c_i^T x.  It is right or wrong, for every q
            // (Corollary 2.1 of the paper).
            if (violation(i, x1) > accepted(i, x1max)) {
                out.lambda[i] = 1;
                out.y = solve_transposed(Vector(C.row(i), C.row(i) + n));
                for (double& v : out.y) v = -v;
                finish_certificate();
                out.x = x1;
                out.violation = violation(i, x1);
                return out;
            }
            continue;
        }
        for (std::size_t t = 0; t < free; ++t) g[t] /= l;
        e.push_back((dot(C.row(i), x1.data(), n) - d[i]) / l);
        rows.push_back(i);
        scale.push_back(l);
    }
    const std::size_t kr = rows.size();
    G.rows = kr;                                             // row-major: the unused rows are at the end
    G.data.resize(kr * free);

    // ---- Stage II: minimise the largest violation ----------------------------------------------------
    Vector q(free, 0.0), value = e;
    const std::size_t max_steps = opt.max_steps ? opt.max_steps : 200 + 20 * (kr + free);
    auto refresh = [&] {
        value = e;
        detail::add_product(1.0, G.data.data(), kr, free, free, q.data(), value.data());
    };
    auto f = [&] { return kr ? *std::max_element(value.begin(), value.end()) : -1.0; };

    if (opt.stage_two == InequalityOptions::StageTwo::ParallelBlocks && free > 1) {
        const std::size_t p = std::max<std::size_t>(1, std::min(opt.blocks, free));
        const std::size_t width = (free + p - 1) / p;        // unknowns per block, m_l in the paper
        std::vector<std::size_t> order(kr);
        while (f() > 0 && out.outer < opt.max_outer) {
            // NaN (overflow in the data) has no order, and std::sort could leave the array.
            if (std::any_of(value.begin(), value.end(), [](double t) { return std::isnan(t); })) break;
            ++out.outer;
            const double before = f();
            // Block 0: orthonormal basis of the gradients of the most violated rows.  All the active
            // rows (those at the maximum) go in, also when they are more than `width`.
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) {
                return value[a] != value[c] ? value[a] > value[c] : a < c;
            });
            std::vector<Matrix> T(p + 1);
            {
                HuangRows basis(free);
                std::vector<Vector> columns;
                Vector v, coefficients;
                for (std::size_t i : order) {
                    const bool active = value[i] >= before - 1e-9 * before;
                    if ((columns.size() >= width && !active) || columns.size() == free) break;
                    v.assign(G.row(i), G.row(i) + free);
                    basis.project(v, coefficients);
                    const double l = norm(v);
                    if (l <= 1e-8) continue;                 // already in the span
                    for (double& t : v) t /= l;
                    basis.add(v.data(), 0.0);
                    columns.push_back(v);
                }
                T[0] = Matrix(free, columns.size());
                for (std::size_t c = 0; c < columns.size(); ++c)
                    for (std::size_t j = 0; j < free; ++j) T[0](j, c) = columns[c][j];
            }
            // "Parallelization": blocks 1..p are groups of coordinates (T_l = columns of the identity).
            std::vector<Vector> move(p + 1);
            std::vector<std::size_t> used(p + 1, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (kr * free > 20000)
#endif
            for (std::ptrdiff_t ll = 0; ll <= static_cast<std::ptrdiff_t>(p); ++ll) {
                const std::size_t l = static_cast<std::size_t>(ll);
                const std::size_t first = l ? std::min(free, (l - 1) * width) : 0;
                const std::size_t count = l ? std::min(free, first + width) - first : T[0].cols;
                if (count == 0) continue;
                Matrix Gl = l ? Matrix(kr, count) : matmul(G, T[0]);      // gradients in the block
                if (l)
                    for (std::size_t i = 0; i < kr; ++i)
                        std::copy(G.row(i) + first, G.row(i) + first + count, Gl.row(i));
                const MinimaxResult r = minimize_max(Gl, value, max_steps);
                used[l] = r.steps;
                move[l].assign(free, 0.0);
                if (l) std::copy(r.y.begin(), r.y.end(), move[l].begin() + static_cast<std::ptrdiff_t>(first));
                else move[l] = matvec(T[0], r.y);
            }
            // "Synchronization": the best combination of q itself and of the p+1 moves (3.3).
            move.push_back(q);
            std::vector<Vector> useful;
            for (Vector& v : move) {
                const double l = v.empty() ? 0.0 : norm(v);
                if (l == 0) continue;
                for (double& t : v) t /= l;
                useful.push_back(std::move(v));
            }
            for (std::size_t s : used) out.steps += s;
            if (useful.empty()) break;
            Matrix Gs(kr, useful.size());
            for (std::size_t i = 0; i < kr; ++i)
                for (std::size_t c = 0; c < useful.size(); ++c) Gs(i, c) = dot(G.row(i), useful[c].data(), free);
            const MinimaxResult r = minimize_max(Gs, value, max_steps);
            out.steps += r.steps;
            for (std::size_t c = 0; c < useful.size(); ++c)
                for (std::size_t j = 0; j < free; ++j) q[j] += r.y[c] * useful[c][j];
            refresh();
            if (before - f() < opt.min_progress * before) break;
        }
        out.finished_by_active_set = f() > 0;
    }

    MinimaxResult last;
    last.status = MinimaxResult::Status::Reached;
    if (f() > 0) {
        last = minimize_max(G, value, max_steps);
        out.steps += last.steps;
        for (std::size_t j = 0; j < free; ++j) q[j] += last.y[j];
    }

    // ---- The answer, judged on the original data -----------------------------------------------------
    out.x = x1;
    for (std::size_t j = 0; j < n; ++j)
        if (free) out.x[j] += dot(Z.row(j), q.data(), free);
    const double xmax = largest(out.x);
    bool good = true;
    for (std::size_t i = 0; i < k; ++i) {
        const double v = violation(i, out.x);
        out.violation = std::max(out.violation, v);
        good = good && v <= accepted(i, xmax);
    }
    for (std::size_t i = 0; i < m; ++i) {
        const double l = norm(Aw.row(i), n);
        out.violation = std::max(out.violation, std::fabs(dot(Aw.row(i), out.x.data(), n) - b[i]) / (l > 0 ? l : 1.0));
    }
    if (good) {
        out.status = Status::Feasible;
    } else if (last.status == MinimaxResult::Status::Minimum) {
        // sum weight_i g_i = 0 with g_i = Z^T c_i / scale_i: so sum lambda_i c_i is in the span of the
        // rows of A, and y follows from the triangular system.
        for (std::size_t j = 0; j < last.active.size(); ++j)
            out.lambda[rows[last.active[j]]] = last.weight[j] / scale[last.active[j]];
        out.y = solve_transposed(matTvec(C, out.lambda));
        for (double& v : out.y) v = -v;
        if (dot(b, out.y) + dot(d, out.lambda) < 0) finish_certificate();
    }
    if (out.status != Status::Infeasible) out.y.clear(), out.lambda.clear(), out.certificate_error = 0;
    return out;
}

// Only inequalities, C x <= d.
inline InequalityResult solve_linear_inequalities(const Matrix& C, const Vector& d, const InequalityOptions& opt = {}) {
    return solve_linear_inequalities(Matrix(0, C.cols), {}, C, d, opt);
}

// A x = b with x >= 0 (Remark 5.1 of the paper): C = -I, d = 0.  This is also "phase one" of the
// simplex method.  In the certificate lambda = A^T y, so that A^T y >= 0 and b^T y < 0.
inline InequalityResult find_nonnegative_solution(const Matrix& A, const Vector& b, const InequalityOptions& opt = {}) {
    Matrix C = Matrix::identity(A.cols);
    for (double& v : C.data) v = -v;
    return solve_linear_inequalities(A, b, C, Vector(A.cols, 0.0), opt);
}

}  // namespace absla
