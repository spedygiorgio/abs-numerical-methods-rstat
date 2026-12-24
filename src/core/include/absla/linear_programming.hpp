// linear_programming.hpp - a primal-dual INTERIOR POINT solver for linear programming (LP), in which the
// linear algebra can be done by Cholesky (the usual choice) or by ABS methods.
//
// WHY IT IS HERE
//   Spedicato & Bonomi (2007) proposed ABS methods for the linear systems of interior point methods, but
//   tested them on single matrices only.  This file closes the loop: the SAME interior point algorithm runs
//   with different linear solvers, so that only the effect of the linear solver is seen.  It is a compact
//   dense code for study, not a replacement for sparse production solvers such as HiGHS.
//
// THE PROBLEM
//        minimise  c^T x     subject to   A x = b ,   0 <= x ,   x_j <= u_j  (u_j may be infinite)
//   mps.hpp reads general LPs from MPS files and converts them to this form.
//
// THE METHOD IN BRIEF  (Mehrotra's predictor-corrector, 1992)
//   Unknowns: x, the slacks t = u - x of the upper bounds, the multipliers y of A x = b, and the multipliers
//   z of x >= 0 and w of x <= u.  At the solution
//        A x = b ,  x + t = u ,  A^T y + z - w = c ,  x_j z_j = 0 ,  t_j w_j = 0 .
//   Interior point methods replace the last two "= 0" by "= mu", keep everything positive, and take Newton
//   steps while mu goes to zero.  Eliminating all other unknowns, each Newton step reduces to
//
//        A D^2 A^T dy = rp + A D^2 h ,        dx = D^2 (A^T dy - h) ,                              (*)
//        D^2 = 1 / (z/x + w/t)   (diagonal)
//
//   with rp, h known vectors.  This is a system of normal equations of the second kind for the matrix A D.
//   Near the solution some entries of D tend to 0 and others to infinity: that is the difficulty.
//
// THE LINEAR SOLVERS
//   Cholesky         factorise A D^2 A^T.  Stops if a pivot is not positive.
//   CholeskyPatched  the same, but a tiny pivot is replaced by a huge number, which amounts to skipping
//                    that row: the classical remedy of codes such as LIPSOL and PCx.
//   CholeskyRefined  CholeskyPatched followed by two steps of iterative refinement on  A dx = rp, as careful
//                    production codes do.  This is the fair competitor of the ABS solvers.
//   AbsNormal        solve (*) as in normal_equations.hpp: Huang's factors  A D = L Q^T, then L L^T dy = rhs.
//   AbsHuang         do not build the right-hand side of (*) either.  With v = D h, (*) says that
//                    q = D^{-1} dx  is the solution of  (A D) q = rp  that is CLOSEST to -v.  This is what
//                    Huang's method computes when it is started from -v instead of 0:
//                            q = -H v + Q t ,    L t = rp ,    H = I - Q Q^T  (the final Abaffian)
//                    and dy follows from  L^T dy = t + Q^T v .  The products that square the condition
//                    number never appear, and A dx = rp holds whatever the accuracy of dy.
//
// NO SOLUTION
//   On an infeasible or unbounded problem the iterates diverge and the iteration stalls, as it does on a problem
//   that is only difficult.  To tell the three cases apart, after a stall the problem is examined with the solver of
//   linear_inequalities.hpp, which gives either a point or a PROOF that there is none (Farkas):
//     1. is there an x with  A x = b, 0 <= x <= u ?          If not: Infeasible, with the proof.
//     2. is there a d with   A d = 0, d >= 0, c^T d = -1,  d_j = 0 where u_j is finite ?
//        If so: Unbounded, because from any feasible x the objective decreases for ever along d.
//   Otherwise an optimum exists and the answer is still Stalled.  Both answers are checked on the data.
#pragma once
#include <functional>
#include <limits>

#include "linear_inequalities.hpp"
#include "normal_equations.hpp"

namespace absla {

struct StandardLp {
    Matrix A;             // m x n, constraints A x = b
    Vector b, c;          // right-hand side and costs
    Vector u;             // upper bounds, infinity where there is none; empty = no upper bounds at all
    double offset = 0;    // constant added to the objective (it appears when variables are shifted)
};

enum class LpLinearSolver { Cholesky, CholeskyPatched, CholeskyRefined, AbsNormal, AbsHuang };

struct LpOptions {
    LpLinearSolver solver = LpLinearSolver::AbsHuang;
    double tol = 1e-8;             // required relative primal/dual infeasibility and gap
    int max_iter = 100;
    double dep_tol = auto_tol;     // ABS: when a row of A D counts as redundant (see normal_equations.hpp)
    bool scale = true;             // equilibrate the rows and columns of A first
    bool diagnose = true;          // after a stall, look for a proof that no solution exists
    // ABS solvers: who computes the factors of A D, nearly all the work.  Empty = huang_factor of
    // normal_equations.hpp; the compiled library passes its blocked version.
    std::function<HuangFactors(const Matrix& AD, double dep_tol)> factorize;
};

enum class LpStatus {
    Optimal,          // all three relative errors below tol
    LinearSolver,     // Cholesky met a pivot <= 0
    Stalled,          // no more progress, iteration limit, or data too far apart to be scaled (then x is empty)
    Infeasible,       // no x satisfies the constraints; y proves it
    Unbounded         // the objective has no minimum; ray proves it
};

struct LpResult {
    LpStatus status = LpStatus::Stalled;
    Vector x, y;                      // primal solution and multipliers of A x = b (the best iterate found)
    // Infeasible: y is instead the proof.  With  g = A^T y  and  s = sum of u_j max(g_j, 0)  over the finite u_j,
    // g_j <= 0 where u_j is infinite and  b^T y - s = 1,  while any feasible x would give  b^T y = g^T x <= s.
    // Unbounded: x satisfies the constraints and  A ray = 0, ray >= 0, c^T ray = -1, ray_j = 0 where u_j is finite.
    Vector ray;
    double objective = 0;             // c^T x + offset; +infinity if Infeasible, -infinity if Unbounded
    int iterations = 0;               // iterations performed
    double primal_error = 0;          // ||A x - b||, ||x + t - u||, relative
    double dual_error = 0;            // ||A^T y + z - w - c||, relative
    double gap = 0;                   // |primal - dual objective|, relative
    std::size_t min_rank = 0;         // ABS: smallest numerical rank of A D met during the iterations
    double error() const { return std::max(primal_error, std::max(dual_error, gap)); }
};

namespace detail {

// One factorisation of A D and the two operations that the interior point method needs from it.
class LpSystem {
public:
    LpSystem(const Matrix& A, const LpOptions& opt)
        : A_(A), kind_(opt.solver), dep_tol_(opt.dep_tol), factorize_(opt.factorize) {}

    // Factorise for the diagonal d (the entries of D, all positive).  False if Cholesky breaks down.
    bool factor(const Vector& d) {
        d_ = d;
        Matrix AD = A_;
        for (std::size_t i = 0; i < AD.rows; ++i)
            for (std::size_t j = 0; j < AD.cols; ++j) AD(i, j) *= d[j];
        if (kind_ == LpLinearSolver::AbsNormal || kind_ == LpLinearSolver::AbsHuang) {
            F_ = factorize_ ? factorize_(AD, dep_tol_) : huang_factor(AD, dep_tol_);
            return true;
        }
        // Cholesky:  A D^2 A^T = C C^T, computed row by row in the lower triangle.
        const std::size_t m = A_.rows;
        C_ = Matrix(m, m, 0.0);
        double largest = 0;                                    // largest diagonal entry of A D^2 A^T
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) C_(i, j) = dot(AD.row(i), AD.row(j), AD.cols);
            largest = std::max(largest, C_(i, i));
        }
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < i; ++j) C_(i, j) = (C_(i, j) - dot(C_.row(i), C_.row(j), j)) / C_(j, j);
            double pivot = C_(i, i) - dot(C_.row(i), C_.row(i), i);
            if (kind_ != LpLinearSolver::Cholesky) {
                if (!(pivot > 1e-30 * largest)) pivot = 1e128; // dividing by it gives dy_i = 0
            } else if (!(pivot > 0)) return false;
            C_(i, i) = std::sqrt(pivot);
        }
        return true;
    }

    // Solve (*): given rp and h, compute dy and dx.
    void solve(const Vector& rp, const Vector& h, Vector& dx, Vector& dy) const {
        const std::size_t m = A_.rows, n = A_.cols;
        Vector v(n);
        for (std::size_t j = 0; j < n; ++j) v[j] = d_[j] * h[j];
        if (kind_ == LpLinearSolver::AbsHuang) {
            bool ignored;
            const Vector t = huang_steps(F_, rp, 1.0, ignored);          // L t = rp
            Vector qv(F_.rank());                                        // Q^T v
            Vector q(n);                                                 // q = -H v + Q t
            for (std::size_t j = 0; j < n; ++j) q[j] = -v[j];
            for (int pass = 0; pass < 2; ++pass)                         // reprojection: H applied twice
                for (std::size_t k = 0; k < F_.rank(); ++k) {
                    const double g = dot(F_.Q[k], q);
                    qv[k] -= g;
                    for (std::size_t j = 0; j < n; ++j) q[j] -= g * F_.Q[k][j];
                }
            for (std::size_t k = 0; k < F_.rank(); ++k)
                for (std::size_t j = 0; j < n; ++j) q[j] += t[k] * F_.Q[k][j];
            for (std::size_t k = 0; k < F_.rank(); ++k) qv[k] += t[k];
            dy = back_substitute(qv);                                    // L^T dy = t + Q^T v
            dx = q;
            for (std::size_t j = 0; j < n; ++j) dx[j] *= d_[j];
            return;
        }
        // The other solvers build the right-hand side  rp + A D v  of (*).
        Vector Dv(n);
        for (std::size_t j = 0; j < n; ++j) Dv[j] = d_[j] * v[j];
        Vector rhs = matvec(A_, Dv);
        for (std::size_t i = 0; i < m; ++i) rhs[i] += rp[i];
        if (kind_ == LpLinearSolver::AbsNormal) {
            bool ignored;
            dy = back_substitute(huang_steps(F_, rhs, 1.0, ignored));
        } else dy = cholesky_solve(rhs);
        dx = matTvec(A_, dy);
        for (std::size_t j = 0; j < n; ++j) dx[j] = d_[j] * d_[j] * (dx[j] - h[j]);
        if (kind_ != LpLinearSolver::CholeskyRefined) return;
        for (int step = 0; step < 2; ++step) {                       // iterative refinement of A dx = rp
            Vector e = matvec(A_, dx);
            for (std::size_t i = 0; i < m; ++i) e[i] = rp[i] - e[i];
            const Vector ey = cholesky_solve(e), ex = matTvec(A_, ey);
            for (std::size_t i = 0; i < m; ++i) dy[i] += ey[i];
            for (std::size_t j = 0; j < n; ++j) dx[j] += d_[j] * d_[j] * ex[j];
        }
    }

    std::size_t rank() const { return F_.rank(); }

private:
    // C C^T g = rhs.
    Vector cholesky_solve(Vector g) const {
        for (std::size_t i = 0; i < g.size(); ++i) g[i] = (g[i] - dot(C_.row(i), g.data(), i)) / C_(i, i);
        for (std::size_t i = g.size(); i-- > 0;) {
            g[i] /= C_(i, i);
            for (std::size_t j = 0; j < i; ++j) g[j] -= C_(i, j) * g[i];
        }
        return g;
    }

    // L^T dy = g on the independent rows.  The multipliers of the redundant rows do not change (dy_i = 0).
    Vector back_substitute(Vector g) const {
        Vector dy(A_.rows, 0.0);
        for (std::size_t k = F_.rank(); k-- > 0;) {
            const Vector& l = F_.L[F_.rows[k]];
            g[k] /= l[k];
            for (std::size_t j = 0; j < k; ++j) g[j] -= l[j] * g[k];
            dy[F_.rows[k]] = g[k];
        }
        return dy;
    }

    const Matrix& A_;
    LpLinearSolver kind_;
    double dep_tol_;
    std::function<HuangFactors(const Matrix&, double)> factorize_;
    Vector d_;
    HuangFactors F_;     // ABS solvers:       A D = L Q^T
    Matrix C_;           // Cholesky solvers:  A D^2 A^T = C C^T
};

// Largest step a <= 1 that keeps v + a dv >= 0.
inline double max_step(const Vector& v, const Vector& dv, const std::vector<char>* active = nullptr) {
    double a = 1.0;
    for (std::size_t j = 0; j < v.size(); ++j)
        if ((!active || (*active)[j]) && dv[j] < 0) a = std::min(a, -v[j] / dv[j]);
    return a;
}

// Geometric equilibration:  A <- R A S  with diagonal R, S that bring the entries of A close to 1.
inline void equilibrate(Matrix& A, Vector& R, Vector& S) {
    R.assign(A.rows, 1.0);
    S.assign(A.cols, 1.0);
    for (int pass = 0; pass < 4; ++pass)
        for (int by_column = 0; by_column < 2; ++by_column) {
            const std::size_t count = by_column ? A.cols : A.rows;
            std::vector<double> lo(count, std::numeric_limits<double>::max()), hi(count, 0.0);
            for (std::size_t i = 0; i < A.rows; ++i)
                for (std::size_t j = 0; j < A.cols; ++j)
                    if (const double a = std::fabs(A(i, j)); a > 0) {
                        const std::size_t k = by_column ? j : i;
                        lo[k] = std::min(lo[k], a);
                        hi[k] = std::max(hi[k], a);
                    }
            for (std::size_t k = 0; k < count; ++k) lo[k] = hi[k] > 0 ? 1.0 / std::sqrt(lo[k]) / std::sqrt(hi[k]) : 1.0;
            for (std::size_t i = 0; i < A.rows; ++i)
                for (std::size_t j = 0; j < A.cols; ++j) A(i, j) *= lo[by_column ? j : i];
            for (std::size_t k = 0; k < count; ++k) (by_column ? S : R)[k] *= lo[k];
        }
}

inline double max_entry(const Vector& v) {
    double m = 0;
    for (double t : v) m = std::max(m, std::fabs(t));
    return m;
}

// After a stall: is there no solution at all?  See "NO SOLUTION" at the top.  Sets status, x, y and ray only when
// the proof is complete.  The bounds u may be infinite; the data are the scaled ones.
inline void diagnose_lp(const Matrix& A, const Vector& b, const Vector& c, const Vector& u, LpResult& out) {
    using Status = InequalityResult::Status;
    const std::size_t m = A.rows, n = A.cols;
    std::vector<std::size_t> bounded, open;
    for (std::size_t j = 0; j < n; ++j) (std::isfinite(u[j]) ? bounded : open).push_back(j);

    // 1.  -x <= 0 and x_j <= u_j
    Matrix C(n + bounded.size(), n);
    Vector d(C.rows, 0.0);
    for (std::size_t j = 0; j < n; ++j) C(j, j) = -1;
    for (std::size_t k = 0; k < bounded.size(); ++k) C(n + k, bounded[k]) = 1, d[n + k] = u[bounded[k]];
    const InequalityResult point = solve_linear_inequalities(A, b, C, d);
    if (point.status == Status::Infeasible) {
        // Its y satisfies  A^T y + C^T lambda = 0 , b^T y + d^T lambda = -1 : ours is -y.  Check it again without lambda.
        Vector y = point.y;
        for (double& v : y) v = -v;
        double value = 0, terms = 0;
        const double largest = max_entry(y);                     // a column may contain rounding errors of y only
        for (std::size_t i = 0; i < m; ++i) value += b[i] * y[i], terms += std::fabs(b[i] * y[i]);
        for (std::size_t j = 0; j < n; ++j) {
            double g = 0, size = 0;
            for (std::size_t i = 0; i < m; ++i) g += A(i, j) * y[i], size = std::max(size, std::fabs(A(i, j)) * largest);
            if (std::isfinite(u[j])) value -= u[j] * std::max(g, 0.0), terms += u[j] * std::max(g, 0.0);
            else if (g > 1e-9 * size) return;
        }
        if (!(value > 1e-9 * terms)) return;
        for (double& v : y) v /= value;
        out.status = LpStatus::Infeasible;
        out.x.clear();
        out.y = y;
        return;
    }
    if (point.status != Status::Feasible || open.empty()) return;

    // 2.  only the variables without upper bound can grow for ever
    Matrix R(m + 1, open.size());
    Vector rhs(m + 1, 0.0);
    rhs[m] = -1;
    for (std::size_t k = 0; k < open.size(); ++k) {
        for (std::size_t i = 0; i < m; ++i) R(i, k) = A(i, open[k]);
        R(m, k) = c[open[k]];
    }
    const InequalityResult ray = find_nonnegative_solution(R, rhs);
    if (ray.status != Status::Feasible) return;
    Vector direction(n, 0.0);
    double slope = 0;
    for (std::size_t k = 0; k < open.size(); ++k) {
        direction[open[k]] = std::max(ray.x[k], 0.0);
        slope += c[open[k]] * direction[open[k]];
    }
    if (!(slope < 0)) return;
    const double longest = max_entry(direction);
    for (std::size_t i = 0; i < m; ++i) {
        double sum = 0, size = 0;
        for (std::size_t j : open) sum += A(i, j) * direction[j], size = std::max(size, std::fabs(A(i, j)) * longest);
        if (std::fabs(sum) > 1e-9 * size) return;
    }
    out.status = LpStatus::Unbounded;
    out.x = point.x;
    for (std::size_t j = 0; j < n; ++j) out.x[j] = std::min(std::max(out.x[j], 0.0), u[j]);
    out.y.clear();
    out.ray = direction;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------
// solve_lp: the interior point method.
// ---------------------------------------------------------------------------------------------
inline LpResult solve_lp(const StandardLp& lp, const LpOptions& opt = {}) {
    const std::size_t m = lp.A.rows, n = lp.A.cols;
    if (lp.b.size() != m || lp.c.size() != n || (!lp.u.empty() && lp.u.size() != n))
        throw std::invalid_argument("solve_lp: wrong size of b, c or u");
    for (double v : lp.u)
        if (!(v > 0)) throw std::invalid_argument("solve_lp: upper bounds must be positive");

    // ---- scaling: x = S x' , and row i multiplied by R_i -----------------------------------------
    Matrix A = lp.A;
    Vector b = lp.b, c = lp.c, u = lp.u, R(m, 1.0), S(n, 1.0);
    if (u.empty()) u.assign(n, std::numeric_limits<double>::infinity());
    if (opt.scale) detail::equilibrate(A, R, S);
    for (std::size_t i = 0; i < m; ++i) b[i] *= R[i];
    for (std::size_t j = 0; j < n; ++j) c[j] *= S[j], u[j] /= S[j];
    // b and c are also divided by their norms, so that x, y and z have moderate size.  Small data must be
    // enlarged too: the starting point and the tolerances below take 1 as the size of the problem.  With
    // b close to zero the size is that of the upper bounds, unless they are larger than 1.  With b = 0 only the
    // bounds give a size: the median, because some may be huge numbers that stand for infinity.
    double largest_u = 0;
    Vector finite_u;
    for (double v : u)
        if (std::isfinite(v)) largest_u = std::max(largest_u, v), finite_u.push_back(v);
    std::sort(finite_u.begin(), finite_u.end());
    auto size_or_one = [](double v) { return v > 0 && std::isfinite(v) ? v : 1.0; };
    const double bnorm = norm(b);
    const double beta = size_or_one(bnorm > 0         ? std::max(bnorm, std::min(1.0, largest_u))
                                    : finite_u.empty() ? 1.0
                                                       : finite_u[finite_u.size() / 2]);
    const double gamma = size_or_one(norm(c));
    for (double& v : b) v /= beta;
    for (double& v : u) v /= beta;
    for (double& v : c) v /= gamma;
    std::vector<char> bounded(n);                 // which variables have an upper bound
    std::size_t pairs = n;                        // number of complementarity products
    double unorm = 0;
    LpResult best;
    double best_error = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < n; ++j) {
        bounded[j] = std::isfinite(u[j]);
        if (bounded[j] || std::isnan(u[j])) {
            // The bounds given are positive (checked above), but one can be so small with respect to the other data that it
            // becomes zero when it is scaled, or the scaling itself overflows.  Then there is no point inside the bounds to
            // start from, and we do not know the answer: Stalled, without a point.
            if (!(u[j] > 0)) {
                best.primal_error = best.dual_error = best.gap = best_error;
                return best;
            }
            ++pairs;
            unorm += u[j] * u[j];
        }
    }
    unorm = std::sqrt(unorm);

    detail::LpSystem system(A, opt);
    Vector x(n), t(n, 1.0), y(m), z(n), w(n, 0.0);
    Vector dx, dy, dz(n), dt(n, 0.0), dw(n, 0.0), h(n), d(n, 1.0);

    // ---- starting point (Mehrotra): least-squares solutions, shifted to be safely positive ----------
    best.min_rank = m;
    if (!system.factor(d)) {
        best.status = LpStatus::LinearSolver;
        best.primal_error = best.dual_error = best.gap = best_error;
        return best;
    }
    system.solve(b, Vector(n, 0.0), x, dy);       // x = minimum-norm solution of A x = b
    Vector dummy;
    system.solve(Vector(m, 0.0), c, dummy, y);    // y = least-squares solution of A^T y = c
    const Vector Aty = matTvec(A, y);
    double shift_x = 0, shift_z = 0;
    for (std::size_t j = 0; j < n; ++j) {
        z[j] = c[j] - Aty[j];
        shift_x = std::max(shift_x, -1.5 * x[j]);
        if (bounded[j]) shift_z = std::max(shift_z, 0.0);        // a negative z_j is taken over by w_j
        else shift_z = std::max(shift_z, -1.5 * z[j]);
    }
    shift_x = std::max(shift_x, 1e-2);
    shift_z = std::max(shift_z, 1e-2);
    for (std::size_t j = 0; j < n; ++j) {
        x[j] += shift_x;
        if (bounded[j]) {
            x[j] = std::min(x[j], 0.5 * u[j]);
            t[j] = u[j] - x[j];
            w[j] = std::max(-z[j], 0.0) + shift_z;
            z[j] = std::max(z[j], 0.0) + shift_z;
        } else z[j] += shift_z;
    }

    const double bn = 1 + norm(b) + unorm, cn = 1 + norm(c);
    int since_best = 0;
    for (int it = 0;; ++it) {
        // ---- residuals and stopping test -------------------------------------------------------------
        Vector rp = matvec(A, x), rd = matTvec(A, y), ru(n, 0.0);
        double mu = 0, primal = 0, dual = dot(b, y);
        for (std::size_t i = 0; i < m; ++i) rp[i] = b[i] - rp[i];
        for (std::size_t j = 0; j < n; ++j) {
            rd[j] = c[j] - rd[j] - z[j] + w[j];
            mu += x[j] * z[j];
            primal += c[j] * x[j];
            if (bounded[j]) {
                ru[j] = u[j] - x[j] - t[j];
                mu += t[j] * w[j];
                dual -= u[j] * w[j];
            }
        }
        mu /= pairs;
        LpResult now;
        now.primal_error = std::hypot(norm(rp), norm(ru)) / bn;
        now.dual_error = norm(rd) / cn;
        // The gap is relative to the objective (offset excluded).  An objective smaller than one unit counts
        // as 1, in the original units or, if these are larger, in the scaled ones.  With huge data one original unit
        // is below the rounding errors, and an optimum equal to zero could never be recognised: hence the 1e-4.
        const double unit = std::min(std::max(1.0, beta * gamma), 1e4);
        now.gap = std::fabs(primal - dual) / (1 / unit + std::fabs(primal));
        const double err = now.error();
        if (!std::isfinite(err)) break;                           // keep the best iterate so far
        best.iterations = it;
        if (err < best_error) {
            if (err < 0.9 * best_error) since_best = 0;
            best_error = err;
            best.primal_error = now.primal_error;
            best.dual_error = now.dual_error;
            best.gap = now.gap;
            best.x = x;
            best.y = y;
        }
        if (err <= opt.tol) {
            best.status = LpStatus::Optimal;
            break;
        }
        if (it >= opt.max_iter || ++since_best > 15) break;

        // ---- Newton matrix ------------------------------------------------------------------------------
        for (std::size_t j = 0; j < n; ++j) d[j] = 1 / std::sqrt(z[j] / x[j] + (bounded[j] ? w[j] / t[j] : 0.0));
        if (!system.factor(d)) {
            best.status = LpStatus::LinearSolver;
            break;
        }
        best.min_rank = std::min(best.min_rank, system.rank());

        // Newton direction for the targets  x z -> rxz + x z ,  t w -> rtw + t w .
        auto direction = [&](const Vector& rxz, const Vector& rtw) {
            for (std::size_t j = 0; j < n; ++j) {
                h[j] = rd[j] - rxz[j] / x[j];
                if (bounded[j]) h[j] += (rtw[j] - w[j] * ru[j]) / t[j];
            }
            system.solve(rp, h, dx, dy);
            for (std::size_t j = 0; j < n; ++j) {
                dz[j] = (rxz[j] - z[j] * dx[j]) / x[j];
                if (bounded[j]) {
                    dt[j] = ru[j] - dx[j];
                    dw[j] = (rtw[j] - w[j] * dt[j]) / t[j];
                }
            }
        };

        // ---- predictor: aim directly at mu = 0 -------------------------------------------------------
        Vector rxz(n), rtw(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            rxz[j] = -x[j] * z[j];
            if (bounded[j]) rtw[j] = -t[j] * w[j];
        }
        direction(rxz, rtw);
        double ap = std::min(detail::max_step(x, dx), detail::max_step(t, dt, &bounded));
        double ad = std::min(detail::max_step(z, dz), detail::max_step(w, dw, &bounded));
        double mu_aff = 0;
        for (std::size_t j = 0; j < n; ++j) {
            mu_aff += (x[j] + ap * dx[j]) * (z[j] + ad * dz[j]);
            if (bounded[j]) mu_aff += (t[j] + ap * dt[j]) * (w[j] + ad * dw[j]);
        }
        mu_aff /= pairs;
        // If the predictor already made good progress, little centring is needed.
        const double sigma = std::pow(std::max(mu_aff, 0.0) / mu, 3);

        // ---- corrector: centring plus the second-order term of the predictor -------------------------
        for (std::size_t j = 0; j < n; ++j) {
            rxz[j] = sigma * mu - x[j] * z[j] - dx[j] * dz[j];
            if (bounded[j]) rtw[j] = sigma * mu - t[j] * w[j] - dt[j] * dw[j];
        }
        direction(rxz, rtw);
        const double keep = 0.995;                                // stay strictly inside
        ap = std::min(1.0, keep * std::min(detail::max_step(x, dx), detail::max_step(t, dt, &bounded)));
        ad = std::min(1.0, keep * std::min(detail::max_step(z, dz), detail::max_step(w, dw, &bounded)));
        for (std::size_t j = 0; j < n; ++j) {
            x[j] += ap * dx[j];
            z[j] += ad * dz[j];
            if (bounded[j]) {
                t[j] += ap * dt[j];
                w[j] += ad * dw[j];
            }
        }
        for (std::size_t i = 0; i < m; ++i) y[i] += ad * dy[i];
    }

    if (opt.diagnose && best.status == LpStatus::Stalled) detail::diagnose_lp(A, b, c, u, best);

    // ---- back to the original units -----------------------------------------------------------------
    for (std::size_t j = 0; j < best.x.size(); ++j) best.x[j] *= beta * S[j];
    if (best.status == LpStatus::Infeasible) {                   // b^T y - s = 1 also in the original units
        for (std::size_t i = 0; i < m; ++i) best.y[i] *= R[i] / beta;
        best.objective = std::numeric_limits<double>::infinity();
        return best;
    }
    if (best.status == LpStatus::Unbounded) {
        for (std::size_t j = 0; j < n; ++j) best.ray[j] *= S[j];
        const double slope = -dot(lp.c, best.ray);
        for (double& v : best.ray) v /= slope;
        best.objective = -std::numeric_limits<double>::infinity();
        return best;
    }
    for (std::size_t i = 0; i < best.y.size(); ++i) best.y[i] *= gamma * R[i];
    best.objective = lp.offset + (best.x.empty() ? 0.0 : dot(lp.c, best.x));
    if (best.x.empty()) best.primal_error = best.dual_error = best.gap = best_error;
    return best;
}

}  // namespace absla
