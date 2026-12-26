// nonlinear.hpp - ABS methods for SYSTEMS OF NONLINEAR EQUATIONS  F(x) = 0,  F: R^n -> R^n.
//
// ------------------------------------------------------------------------------------------------
// THE IDEA IN PLAIN WORDS
// ------------------------------------------------------------------------------------------------
// Newton's method solves F(x) = 0 by repeating
//
//        J(x_k) t = -F(x_k),      x_{k+1} = x_k + t,
//
// where J is the Jacobian matrix: its i-th row a_i(x)^T is the gradient of the i-th component
// f_i.  Every row of J and every component of F is evaluated at the SAME point x_k.
//
// A linear ABS method solves a linear system one equation at a time: after step i the current
// point y_{i+1} satisfies the first i equations, and the next equations are processed in the
// directions p_i that do not spoil the equations already solved (the rows of the projection
// matrix H_i are orthogonal to the previous rows).
//
// The NONLINEAR ABS class (Abaffy, Galantai, Spedicato, Numer. Math. 51, 1987 = [NM87] in
// papers/LITERATURE.md; reviewed by Galantai and Spedicato in 2007) exploits exactly this:
// when equation i is processed, the point y_i already "knows" the first i-1 equations, so it is
// a better point than x_k.  The method therefore evaluates f_i AND its gradient a_i AT y_i:
//
//     y_1 = x_k,  H_1 = I
//     for i = 1..n:
//         a_i = grad f_i(y_i)                      (row i of the Jacobian, at the moving point)
//         p_i = H_i^T z_i                          (search direction; z_i chooses the method)
//         y_{i+1} = y_i - f_i(y_i) / (p_i^T a_i) * p_i
//         H_{i+1} = H_i - H_i a_i p_i^T / (p_i^T a_i)
//     x_{k+1} = y_{n+1}
//
// It is a Gauss-Seidel-like version of Newton: new information is used as soon as it exists.
// Each major iteration ("sweep") costs n component evaluations f_i and n gradient rows, the same
// as one Newton step, but the rows are taken at better points.  Local convergence is
// quadratic, like Newton [NM87].  Two classical methods are members of the class:
//   * Brown's method (1969)  = nonlinear implicit LU (z_i = e_j, column pivoting);
//   * Brent's method (1973)  = nonlinear Huang (orthogonal projections, done with an
//                              orthonormal basis of the remaining subspace).
//
// The codes of Bodon, Del Popolo, Luksan and Spedicato (arXiv math/0106029) are the
// direct model of this file: nl-huang1 (Huang / modified Huang with an explicit symmetric H),
// nl-huang2 (the same through the stored directions P) and nl-ilu (implicit LU with column
// pivoting), with the same treatment of dependent rows, the same four stopping criteria and the
// same optional "halving" line search.  The Fortran sources are lost; this is a rewrite from the
// published description.
//
// ------------------------------------------------------------------------------------------------
// WHAT IS IMPLEMENTED HERE
// ------------------------------------------------------------------------------------------------
//   NonlinearMethod::Huang             nl-huang1: explicit symmetric H, z_i = a_i
//   NonlinearMethod::ModifiedHuang     nl-huang1: same but with the "reprojected" direction
//                                      p_i = H_i (H_i a_i) (more stable)
//   NonlinearMethod::HuangOrthonormal  Brent-type: H_i = Q_i Q_i^T kept through an orthonormal
//                                      basis Q_i (n x (n-i+1)); mathematically = Huang
//   NonlinearMethod::ImplicitLU        nl-ilu / Brown-type: z_i = e_j with column pivoting,
//                                      H stored compactly (only the "free" rows matter)
//   NonlinearMethod::Newton            the classical reference: full Jacobian at x_k, LU with
//                                      partial pivoting
//
// Two ways to obtain derivatives, plus the trick that makes the ABS methods cheaper:
//   Derivatives::Analytic                 the user supplies grad f_i(x) (one row at a time)
//   Derivatives::FiniteDifference         forward differences, n per row (like a FD Newton)
//   Derivatives::ReducedFiniteDifference  ONLY the derivatives the method really uses.  The
//        update needs H_i a_i, i.e. the derivatives of f_i along the n-i+1 directions that span
//        the range of H_i^T, not the whole gradient.  So row i needs n-i+1 directional
//        derivatives instead of n: n(n+1)/2 per sweep instead of n^2.  This is the historical
//        advantage of Brown's and Brent's methods over Newton.  Available for ImplicitLU and
//        HuangOrthonormal (the methods that have an explicit basis of that range); the others
//        fall back to FiniteDifference.
//
// And two choices of the point at which rows are evaluated (RowPoint):
//   RowPoint::Moving  (default) the true nonlinear ABS method above (rows at y_i);
//   RowPoint::Frozen  rows at x_k: the sweep is then just a linear ABS solve of the Newton system
//                     J(x_k) t = -F(x_k), so the iterates are Newton's (useful as a check, and
//                     the textbook "Newton + ABS linear solver" combination).
//
// Every run returns detailed statistics (NonlinearStats): sweeps, component evaluations,
// scalar partial derivatives obtained, estimated multiplications of the linear algebra and time,
// plus the history of ||F||_inf for estimating the convergence order (estimated_order()).
//
// Conventions follow matrix.hpp: 0-based indices, Vector = std::vector<double>.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "matrix.hpp"

namespace absla {

// ------------------------------------------------------------------------------------------------
// Problem definition
// ------------------------------------------------------------------------------------------------

// A square nonlinear system F(x) = 0, given COMPONENT BY COMPONENT, because the ABS methods
// process one equation at a time and never need the whole vector F at once.
//
//   f(i, x)          returns f_i(x)                         (i = 0..n-1)
//   grad(i, x, g)    writes the gradient of f_i at x into g[0..n-1] (= row i of the Jacobian).
//                    Optional: leave it empty and choose finite differences.
struct NonlinearSystem {
    std::size_t n = 0;
    std::function<double(std::size_t, const Vector&)> f;
    std::function<void(std::size_t, const Vector&, double*)> grad;
};

enum class NonlinearMethod { Huang, ModifiedHuang, HuangOrthonormal, ImplicitLU, Newton };
enum class Derivatives { Analytic, FiniteDifference, ReducedFiniteDifference };
enum class RowPoint { Moving, Frozen };

// Why the iteration stopped (the four criteria of math/0106029, plus breakdowns).
enum class NonlinearStop {
    Residual,        // ||F(x)||_inf <= eps_f                          (success)
    SmallStep,       // ||x_{k+1}-x_k||_inf <= xtol ||x_k||_inf        (paper's mark "(x)")
    NoProgress,      // best ||F|| not improved in the last no_progress sweeps ("(o)"/"(div)")
    MaxIterations,   // itmax reached
    Breakdown,       // Newton: singular Jacobian; ABS: every row dependent / non-finite values
    LocalMinimum     // stationary point of ||F|| that is not a solution (nonlinear_robust.hpp only)
};

inline const char* to_string(NonlinearStop s) {
    switch (s) {
        case NonlinearStop::Residual: return "residual";
        case NonlinearStop::SmallStep: return "small step";
        case NonlinearStop::NoProgress: return "no progress";
        case NonlinearStop::MaxIterations: return "max iterations";
        case NonlinearStop::LocalMinimum: return "local minimum of ||F||";
        default: return "breakdown";
    }
}
inline const char* to_string(NonlinearMethod m) {
    switch (m) {
        case NonlinearMethod::Huang: return "Huang";
        case NonlinearMethod::ModifiedHuang: return "modified Huang";
        case NonlinearMethod::HuangOrthonormal: return "Huang (orthonormal, Brent)";
        case NonlinearMethod::ImplicitLU: return "implicit LU (Brown)";
        default: return "Newton";
    }
}

struct NonlinearOptions {
    Derivatives derivatives = Derivatives::Analytic;
    RowPoint row_point = RowPoint::Moving;
    // Linear-dependence test: row i is treated as dependent (and skipped, y_{i+1} = y_i, as in
    // the Fortran codes) when |delta_i| <= dep_tol * ||a_i||^2 for the Huang family, or when
    // the largest |(H_i a_i)_j| <= dep_tol * ||a_i|| for implicit LU.  For Newton it is the
    // relative pivot threshold of the LU factorisation.
    double dep_tol = 1e-13;
    double eps_f = 1e-12;       // criterion 1: ||F(x)||_inf <= eps_f
    double xtol = 1e-15;       // criterion 2: ||x_{k+1}-x_k||_inf <= xtol * ||x_k||_inf
    int no_progress = 10;       // criterion 3: n_s sweeps without improving the best ||F||_inf
    int max_iter = 100;         // criterion 4: itmax
    bool line_search = false;   // halving line search when ||F|| increases (math/0106029 §2)
    int max_halvings = 20;      // n_half
    double fd_rel_step = 1.4901161193847656e-08;  // sqrt(machine eps): relative FD step
};

// Cost accounting.  "Partial derivatives" counts every scalar derivative quantity obtained:
// an analytic gradient row counts n, one finite-difference directional derivative counts 1.
// It is the "Jacobian row by row" cost: Newton needs n^2 per iteration, the reduced ABS
// methods n(n+1)/2.
struct NonlinearStats {
    int iterations = 0;                 // major iterations (sweeps / Newton steps)
    long long component_evals = 0;      // scalar evaluations of some f_i (all uses, FD included)
    long long gradient_rows = 0;        // analytic gradient rows requested
    long long partial_derivatives = 0;  // scalar derivatives obtained (see above)
    long long multiplications = 0;      // estimated multiplications of the linear algebra
    long long dependent_rows = 0;       // rows skipped by the dependence test
    int halvings = 0;                   // line-search halvings performed
    double seconds = 0.0;
};

struct NonlinearResult {
    Vector x;                       // best point found (smallest ||F||_inf)
    double fnorm = 0.0;             // ||F(x)||_inf at that point
    int best_iteration = 0;         // the sweep where it was found (paper's it_{||F||})
    bool converged = false;         // true iff stop == Residual
    NonlinearStop stop = NonlinearStop::MaxIterations;
    std::vector<double> history;    // ||F(x_k)||_inf for k = 0, 1, ... (x_0 included)
    std::vector<Vector> iterates;   // x_0, x_1, ... (only if keep_iterates was requested)
    NonlinearStats stats;
};

// Estimated order of convergence from the last three useful residual norms:
//   q ~ log(e_{k+1}/e_k) / log(e_k/e_{k-1}).
// 1 = linear, 2 = quadratic.  Values below `floor` (round-off level) are ignored.
inline double estimated_order(const std::vector<double>& h, double floor = 1e-13) {
    std::vector<double> e;
    for (double v : h)
        if (v > floor && std::isfinite(v)) e.push_back(v);
    if (e.size() < 3) return std::numeric_limits<double>::quiet_NaN();
    const std::size_t k = e.size() - 2;
    const double num = std::log(e[k + 1] / e[k]), den = std::log(e[k] / e[k - 1]);
    return den == 0.0 ? std::numeric_limits<double>::quiet_NaN() : num / den;
}

namespace detail_nl {

// Largest |v_i|; infinity if v contains NaN.  std::max alone would skip a NaN, because every comparison with
// it is false: a point where F is not defined would then look like a solution, with ||F|| = 0.
inline double inf_norm(const Vector& v) {
    double s = 0.0;
    for (double t : v) {
        if (std::isnan(t)) return std::numeric_limits<double>::infinity();
        s = std::max(s, std::fabs(t));
    }
    return s;
}

// Wraps the user's system and counts every evaluation, so that the statistics are exact.
struct Evaluator {
    const NonlinearSystem& sys;
    const NonlinearOptions& opt;
    NonlinearStats& st;
    Vector work;  // scratch point for finite differences

    Evaluator(const NonlinearSystem& s, const NonlinearOptions& o, NonlinearStats& t)
        : sys(s), opt(o), st(t), work(s.n) {}

    double f(std::size_t i, const Vector& x) {
        ++st.component_evals;
        return sys.f(i, x);
    }
    // The full residual vector, used by the stopping test and the line search.
    Vector F(const Vector& x) {
        Vector r(sys.n);
        for (std::size_t i = 0; i < sys.n; ++i) r[i] = f(i, x);
        return r;
    }
    // Directional derivative  grad f_i(x)^T d  by a forward difference; fx = f_i(x) is known.
    // Step: h = fd_rel_step * max(1, ||x||) / ||d||, i.e. a relative perturbation of the point.
    double directional(std::size_t i, const Vector& x, double fx, const double* d) {
        double dn = norm(d, sys.n);
        if (dn == 0.0) return 0.0;
        double h = opt.fd_rel_step * std::max(1.0, norm(x)) / dn;
        for (std::size_t k = 0; k < sys.n; ++k) work[k] = x[k] + h * d[k];
        ++st.partial_derivatives;
        ++st.component_evals;
        return (sys.f(i, work) - fx) / h;
    }
    // The whole gradient row: analytic if available and requested, else n forward differences
    // along the coordinate axes (cheaper than the general directional formula: one coordinate
    // is perturbed at a time).
    void gradient(std::size_t i, const Vector& x, double fx, double* g) {
        const std::size_t n = sys.n;
        if (opt.derivatives == Derivatives::Analytic) {
            if (!sys.grad) throw std::invalid_argument("NonlinearSystem: no analytic gradient given");
            sys.grad(i, x, g);
            ++st.gradient_rows;
            st.partial_derivatives += static_cast<long long>(n);
            return;
        }
        work = x;
        for (std::size_t k = 0; k < n; ++k) {
            double h = opt.fd_rel_step * std::max(1.0, std::fabs(x[k]));
            work[k] = x[k] + h;
            h = work[k] - x[k];  // the step actually representable in floating point
            g[k] = (sys.f(i, work) - fx) / h;
            work[k] = x[k];
        }
        st.component_evals += static_cast<long long>(n);
        st.partial_derivatives += static_cast<long long>(n);
    }
};

// ------------------------------------------------------------------------------------------------
// One SWEEP of the nonlinear ABS method: from x (= y_1) to y_{n+1}.
//
// Common structure of every variant:
//   * "point" is where row i is evaluated: y_i (Moving) or x_k (Frozen).
//   * The quantity to annihilate is the LINEARISED residual of equation i at y_i,
//         res_i = f_i(point) + a_i(point)^T (y_i - point),
//     which is just f_i(y_i) in the Moving mode (y_i = point).  In the Frozen mode it is the
//     residual of the Newton system J(x_k) t = -F(x_k) at t = y_i - x_k, so the sweep is a
//     linear ABS solve of that system.
//   * Step:  y_{i+1} = y_i - res_i / (p_i^T a_i) * p_i.
// Returns false on a breakdown (non-finite numbers).
// ------------------------------------------------------------------------------------------------

// Linearised residual (see above); g must hold a_i(point) when frozen.
inline double linearised(double f_point, const double* g, const Vector& y, const Vector& point,
                         bool frozen, NonlinearStats& st) {
    if (!frozen) return f_point;
    double s = f_point;
    for (std::size_t k = 0; k < y.size(); ++k) s += g[k] * (y[k] - point[k]);
    st.multiplications += static_cast<long long>(y.size());
    return s;
}

// ---- Huang and modified Huang with an explicit symmetric H (nl-huang1) ----------------------
//   Huang:          p_i = H_i a_i,          delta_i = p_i^T a_i
//   modified Huang: s_i = H_i a_i, p_i = H_i s_i (reprojection), delta_i = p_i^T a_i
//   update (H symmetric, H a = p in exact arithmetic):  H_{i+1} = H_i - p_i p_i^T / (p_i^T p_i)
// The paper writes delta_i = p_i^T p_i for the modified method: in exact arithmetic it is equal
// to p_i^T a_i (H is an orthogonal projector); we use p_i^T a_i in the step, which keeps the
// linearised equation i exactly satisfied, and p_i^T p_i in the projector update, which keeps
// H a projector.  Only the upper triangle is updated (symmetry forced, as in the Fortran code).
inline bool sweep_huang(Evaluator& ev, Vector& y, bool modified, bool frozen) {
    const std::size_t n = y.size();
    NonlinearStats& st = ev.st;
    const Vector point0 = y;  // x_k
    Matrix H = Matrix::identity(n);
    Vector a(n), p(n), s(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vector& point = frozen ? point0 : y;
        double fp = ev.f(i, point);
        ev.gradient(i, point, fp, a.data());
        double res = linearised(fp, a.data(), y, point, frozen, st);
        // s = H a  (H symmetric, stored in full but updated on the upper triangle)
        for (std::size_t r = 0; r < n; ++r) s[r] = dot(H.row(r), a.data(), n);
        st.multiplications += static_cast<long long>(n * n);
        if (modified) {
            for (std::size_t r = 0; r < n; ++r) p[r] = dot(H.row(r), s.data(), n);
            st.multiplications += static_cast<long long>(n * n);
        } else {
            p = s;
        }
        double delta = dot(p, a), pp = dot(p, p), aa = dot(a, a);
        st.multiplications += static_cast<long long>(3 * n);
        if (!std::isfinite(delta) || !std::isfinite(res)) return false;
        if (std::fabs(delta) <= ev.opt.dep_tol * aa || pp == 0.0) {  // dependent row: skip
            ++st.dependent_rows;
            continue;
        }
        double beta = res / delta;
        for (std::size_t k = 0; k < n; ++k) y[k] -= beta * p[k];
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = r; c < n; ++c) {
                double v = H(r, c) - p[r] * p[c] / pp;
                H(r, c) = v;
                H(c, r) = v;
            }
        st.multiplications += static_cast<long long>(n + n * (n + 1) / 2);
    }
    return true;
}

// ---- Huang through an orthonormal basis (Brent-type) ----------------------------------------
// H_i = Q_i Q_i^T where the k = n-i+1 columns of Q_i are an orthonormal basis of the subspace
// orthogonal to the rows already processed.  Step i:
//     w = Q^T a_i              (k numbers: the derivatives of f_i along the columns of Q)
//     p = Q w  (= H_i a_i, the Huang direction),  delta = p^T a_i = w^T w
//     y <- y - res / delta * p
//     Q <- Q * R, where R is the Householder reflector that maps w to -sign(w_0)||w|| e_0;
//          the first new column is then parallel to p and is dropped (k decreases by one).
// With Derivatives::ReducedFiniteDifference the vector w is obtained directly with k
// directional differences along the columns of Q: n(n+1)/2 derivatives per sweep in total.
inline bool sweep_huang_orthonormal(Evaluator& ev, Vector& y, bool frozen) {
    const std::size_t n = y.size();
    NonlinearStats& st = ev.st;
    const Vector point0 = y;
    const bool reduced = ev.opt.derivatives == Derivatives::ReducedFiniteDifference;
    // Q stored column-major as k columns of length n (column j at Qc[j]).
    std::vector<Vector> Qc(n, Vector(n, 0.0));
    for (std::size_t j = 0; j < n; ++j) Qc[j][j] = 1.0;
    Vector a(n), w, p(n), v;
    double sweep_scale2 = 0.0;  // reduced mode: largest ||w||^2 met in this sweep
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t k = Qc.size();
        const Vector& point = frozen ? point0 : y;
        double fp = ev.f(i, point);
        w.assign(k, 0.0);
        double anorm2;
        if (reduced) {
            // k directional derivatives; ||a||^2 is not available, so the dependence test
            // compares ||w||^2 with the largest ||w||^2 seen so far in this sweep.
            for (std::size_t j = 0; j < k; ++j) w[j] = ev.directional(i, point, fp, Qc[j].data());
            sweep_scale2 = std::max(sweep_scale2, dot(w, w));
            anorm2 = sweep_scale2;
        } else {
            ev.gradient(i, point, fp, a.data());
            for (std::size_t j = 0; j < k; ++j) w[j] = dot(Qc[j], a);
            st.multiplications += static_cast<long long>(n * k);
            anorm2 = dot(a, a);
        }
        double res;
        if (!frozen) {
            res = fp;
        } else if (!reduced) {
            res = linearised(fp, a.data(), y, point, true, st);
        } else {
            // a^T (y - x_k): y - x_k lies in span of the directions already used, so it needs
            // the full gradient; reduced derivatives are therefore not combined with Frozen.
            throw std::invalid_argument("RowPoint::Frozen needs full gradients");
        }
        double ww = dot(w, w);
        if (!std::isfinite(ww) || !std::isfinite(res)) return false;
        if (ww <= ev.opt.dep_tol * anorm2 || ww == 0.0) {  // a_i (numerically) in span of old rows
            ++st.dependent_rows;
            continue;
        }
        // p = Q w
        std::fill(p.begin(), p.end(), 0.0);
        for (std::size_t j = 0; j < k; ++j)
            for (std::size_t r = 0; r < n; ++r) p[r] += Qc[j][r] * w[j];
        st.multiplications += static_cast<long long>(n * k);
        double beta = res / ww;
        for (std::size_t r = 0; r < n; ++r) y[r] -= beta * p[r];
        // Householder vector v = w + sign(w_0)||w|| e_0, reflector R = I - 2 v v^T / (v^T v).
        v = w;
        double wn = std::sqrt(ww);
        v[0] += (w[0] >= 0 ? wn : -wn);
        double vv = dot(v, v);
        // Q R = Q - (2/vv) (Q v) v^T.  Column 0 of Q R is parallel to p: drop it.
        Vector Qv(n, 0.0);
        for (std::size_t j = 0; j < k; ++j)
            for (std::size_t r = 0; r < n; ++r) Qv[r] += Qc[j][r] * v[j];
        for (std::size_t j = 1; j < k; ++j) {
            double c = 2.0 * v[j] / vv;
            for (std::size_t r = 0; r < n; ++r) Qc[j][r] -= c * Qv[r];
        }
        Qc.erase(Qc.begin());
        st.multiplications += static_cast<long long>(2 * n * k + n);
    }
    return true;
}

// ---- implicit LU with column pivoting (nl-ilu, Brown-type) ----------------------------------
// z_i = e_j with j = argmax_l |(H_i a_i)_l|.  Then p_i = row j of H_i, delta_i = (H_i a_i)_j,
// and the update makes row j of H zero.  After i-1 steps the nonzero ("free") rows of H are
//     row r = e_r^T + sum_{c pivoted} K(r,c) e_c^T,      r not pivoted,
// so only the (n-i+1) x (i-1) block K must be stored and updated: (n-i)(i) multiplications per
// step, about n^3/6 per sweep, plus n^3/6 for g = H a.  (math/0106029 quotes n^3/3 in total.)
// With Derivatives::ReducedFiniteDifference, g_r = grad f_i^T (row r of H) is obtained by one
// directional difference per free row: n-i+1 per equation, n(n+1)/2 per sweep (Brown's count).
inline bool sweep_implicit_lu(Evaluator& ev, Vector& y, bool frozen) {
    const std::size_t n = y.size();
    NonlinearStats& st = ev.st;
    const Vector point0 = y;
    const bool reduced = ev.opt.derivatives == Derivatives::ReducedFiniteDifference;
    if (reduced && frozen) throw std::invalid_argument("RowPoint::Frozen needs full gradients");
    Matrix K(n, n, 0.0);                  // K(r,c): r free, c pivoted (other entries unused)
    std::vector<std::size_t> freeidx(n), piv;
    for (std::size_t r = 0; r < n; ++r) freeidx[r] = r;
    Vector a(n), g(n), d(n), p(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vector& point = frozen ? point0 : y;
        double fp = ev.f(i, point);
        double anorm = 0.0;
        if (reduced) {
            for (std::size_t r : freeidx) {
                std::fill(d.begin(), d.end(), 0.0);  // d = row r of H
                d[r] = 1.0;
                for (std::size_t c : piv) d[c] = K(r, c);
                g[r] = ev.directional(i, point, fp, d.data());
                anorm = std::max(anorm, std::fabs(g[r]));
            }
        } else {
            ev.gradient(i, point, fp, a.data());
            for (std::size_t r : freeidx) {
                double s = a[r];
                for (std::size_t c : piv) s += K(r, c) * a[c];
                g[r] = s;
            }
            st.multiplications += static_cast<long long>(freeidx.size() * piv.size());
            anorm = norm(a);
        }
        double res = linearised(fp, a.data(), y, point, frozen, st);
        // column pivoting: the free row with the largest |g_r|
        std::size_t jpos = 0;
        double gmax = -1.0;
        for (std::size_t q = 0; q < freeidx.size(); ++q)
            if (std::fabs(g[freeidx[q]]) > gmax) { gmax = std::fabs(g[freeidx[q]]); jpos = q; }
        if (!std::isfinite(gmax) || !std::isfinite(res)) return false;
        if (freeidx.empty() || gmax <= ev.opt.dep_tol * anorm || gmax == 0.0) {
            ++st.dependent_rows;
            continue;
        }
        const std::size_t j = freeidx[jpos];
        const double delta = g[j];
        // p = row j of H (sparse: 1 in column j, K(j,c) in the pivoted columns)
        const double beta = res / delta;
        y[j] -= beta;
        for (std::size_t c : piv) y[c] -= beta * K(j, c);
        // H <- H - g p^T / delta, restricted to the free rows r != j.  Row j becomes zero.
        // For free r: new K(r,c) = K(r,c) - g_r/delta * K(j,c) (c pivoted), and the new pivoted
        // column j gets K(r,j) = -g_r/delta.
        freeidx.erase(freeidx.begin() + static_cast<std::ptrdiff_t>(jpos));
        for (std::size_t r : freeidx) {
            double m = g[r] / delta;
            for (std::size_t c : piv) K(r, c) -= m * K(j, c);
            K(r, j) = -m;
        }
        st.multiplications += static_cast<long long>(freeidx.size() * (piv.size() + 1) + piv.size() + 1);
        piv.push_back(j);
    }
    return true;
}

// ---- classical Newton: J(x_k) t = -F(x_k) by LU with partial pivoting -------------------------
// Returns false if the Jacobian is (numerically) singular.
inline bool newton_step(Evaluator& ev, Vector& x) {
    const std::size_t n = x.size();
    NonlinearStats& st = ev.st;
    Matrix J(n, n);
    Vector t(n);
    for (std::size_t i = 0; i < n; ++i) {
        double fx = ev.f(i, x);
        t[i] = -fx;
        ev.gradient(i, x, fx, J.row(i));
    }
    double scale = 0.0;
    for (double v : J.data) scale = std::max(scale, std::fabs(v));
    // Gaussian elimination with partial pivoting, n^3/3 multiplications
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t piv = k;
        for (std::size_t r = k + 1; r < n; ++r)
            if (std::fabs(J(r, k)) > std::fabs(J(piv, k))) piv = r;
        if (!(std::fabs(J(piv, k)) > ev.opt.dep_tol * scale)) return false;
        if (piv != k) {
            for (std::size_t c = 0; c < n; ++c) std::swap(J(k, c), J(piv, c));
            std::swap(t[k], t[piv]);
        }
        for (std::size_t r = k + 1; r < n; ++r) {
            double m = J(r, k) / J(k, k);
            for (std::size_t c = k + 1; c < n; ++c) J(r, c) -= m * J(k, c);
            t[r] -= m * t[k];
        }
        st.multiplications += static_cast<long long>((n - k - 1) * (n - k));
    }
    for (std::size_t k = n; k-- > 0;) {
        double s = t[k];
        for (std::size_t c = k + 1; c < n; ++c) s -= J(k, c) * t[c];
        t[k] = s / J(k, k);
    }
    st.multiplications += static_cast<long long>(n * (n + 1) / 2);
    for (std::size_t k = 0; k < n; ++k) x[k] += t[k];
    return true;
}

}  // namespace detail_nl

// The part that does not depend on the method: the major iterations, the stopping criteria and the optional halving
// line search.  sweep(evaluator, x) replaces x by the next major iterate and returns false on a breakdown.
namespace detail_nl {

template <class Sweep>
NonlinearResult iterate(const NonlinearSystem& sys, Vector x0, const NonlinearOptions& opt, bool keep_iterates,
                        Sweep sweep) {
    NonlinearResult res;
    auto t0 = std::chrono::steady_clock::now();
    Evaluator ev(sys, opt, res.stats);

    Vector x = std::move(x0);
    double fn = inf_norm(ev.F(x));
    res.history.push_back(fn);
    if (keep_iterates) res.iterates.push_back(x);
    res.x = x;
    res.fnorm = fn;
    int since_best = 0;

    auto finish = [&](NonlinearStop s) {
        res.stop = s;
        res.converged = (s == NonlinearStop::Residual);
        res.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    if (fn <= opt.eps_f) return finish(NonlinearStop::Residual);

    for (int it = 1; it <= opt.max_iter; ++it) {
        Vector xold = x;
        bool ok = true;
        ok = sweep(ev, x);
        res.stats.iterations = it;
        if (!ok) { x = xold; return finish(NonlinearStop::Breakdown); }
        double fnew = inf_norm(ev.F(x));
        // Optional line search of math/0106029: while ||F|| grew, move half-way back to x_{k-1}.
        if (opt.line_search) {
            for (int h = 0; h < opt.max_halvings && !(fnew < fn); ++h) {
                for (std::size_t k = 0; k < x.size(); ++k) x[k] = 0.5 * (xold[k] + x[k]);
                fnew = inf_norm(ev.F(x));
                ++res.stats.halvings;
            }
        }
        if (!std::isfinite(fnew)) { x = xold; return finish(NonlinearStop::Breakdown); }
        res.history.push_back(fnew);
        if (keep_iterates) res.iterates.push_back(x);
        if (fnew < res.fnorm) {
            res.fnorm = fnew;
            res.x = x;
            res.best_iteration = it;
            since_best = 0;
        } else {
            ++since_best;
        }
        if (fnew <= opt.eps_f) { res.fnorm = fnew; res.x = x; res.best_iteration = it; return finish(NonlinearStop::Residual); }
        double dx = 0.0;
        for (std::size_t k = 0; k < x.size(); ++k) dx = std::max(dx, std::fabs(x[k] - xold[k]));
        if (dx <= opt.xtol * inf_norm(xold)) return finish(NonlinearStop::SmallStep);
        if (since_best >= opt.no_progress) return finish(NonlinearStop::NoProgress);
        fn = fnew;
    }
    return finish(NonlinearStop::MaxIterations);
}

}  // namespace detail_nl

// ------------------------------------------------------------------------------------------------
// The driver: major iterations, stopping criteria and the optional halving line search.
//
//   NonlinearResult r = solve_nonlinear(sys, x0, NonlinearMethod::ImplicitLU);
//
// keep_iterates = true stores every x_k in r.iterates (for tests and plots).
// ------------------------------------------------------------------------------------------------
inline NonlinearResult solve_nonlinear(const NonlinearSystem& sys, Vector x0, NonlinearMethod method,
                                       NonlinearOptions opt = {}, bool keep_iterates = false) {
    using namespace detail_nl;
    if (sys.n == 0 || x0.size() != sys.n || !sys.f)
        throw std::invalid_argument("solve_nonlinear: inconsistent system / starting point");
    // Reduced finite differences only make sense for the methods with an explicit basis.
    if (opt.derivatives == Derivatives::ReducedFiniteDifference &&
        method != NonlinearMethod::ImplicitLU && method != NonlinearMethod::HuangOrthonormal)
        opt.derivatives = Derivatives::FiniteDifference;
    const bool frozen = opt.row_point == RowPoint::Frozen;
    return iterate(sys, std::move(x0), opt, keep_iterates, [&](Evaluator& ev, Vector& x) {
        switch (method) {
            case NonlinearMethod::Huang: return sweep_huang(ev, x, false, frozen);
            case NonlinearMethod::ModifiedHuang: return sweep_huang(ev, x, true, frozen);
            case NonlinearMethod::HuangOrthonormal: return sweep_huang_orthonormal(ev, x, frozen);
            case NonlinearMethod::ImplicitLU: return sweep_implicit_lu(ev, x, frozen);
            default: return newton_step(ev, x);
        }
    });
}

}  // namespace absla
