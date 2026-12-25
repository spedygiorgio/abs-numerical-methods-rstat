// nonlinear_least_squares.hpp - NONLINEAR LEAST SQUARES with the ORTHOGONALLY SCALED ABS subclass:
//
//        minimise  F(x) = f(x)^T f(x) = sum_i f_i(x)^2,      f: R^n -> R^m,   usually m >= n.
//
// ================================================================================================
// SOURCES, AND WHAT IS OUR OWN DERIVATION
// ================================================================================================
//   [SH92] E. Spedicato, Z. Huang, "An orthogonally scaled ABS method for nonlinear least squares
//          problems", Optim. Methods Softw. 1 (1992) 233-242.  Its Algorithm QR-LSQ is the variant
//          `Columns` below, without damping: the test compares them iterate by iterate.  The paper
//          proves that it converges locally to a minimiser of f^T f, Q-linearly if F(x*) is small and
//          Q-quadratically if F(x*) = 0.
//   [H92]  Z. Huang, "A class of ABS methods for nonlinear least squares problems", report DMSIA
//          3/92, Bergamo (then Ricerca Operativa), and the experiments of S. Giudici (dissertation,
//          Bergamo 1993).  WE HAVE NEITHER OF THEM.  Spedicato and Xia (NATO ASI 434, 1994, ch. 11,
//          sec. 6) report that the method is "extremely fast when it converges, usually
//          outperforming the pure Gauss-Newton method".
// This file was first written from the definition of the class alone, before we had [SH92]; the paper
// confirmed the formulas.  [SH92] uses the classical Gram-Schmidt process and advises the modified or
// the reorthogonalised one for accuracy: here it is the modified one, repeated.
// The other variants, the local convergence condition, the damping and the term S are ours.
//
// ================================================================================================
// FROM GAUSS-NEWTON TO THE ABS SWEEP
// ================================================================================================
// Gauss-Newton replaces f by its linear model at x_k and solves the linear least-squares problem
//        min_s || f(x_k) + J(x_k) s ||,      x_{k+1} = x_k + s,        J = Jacobian, m x n.
// The implicit QR algorithm of the ABS class (implicit_qr.hpp) solves that problem in n steps.
// Step i builds a search vector p_i and the scaling vector v_i = J p_i, orthogonal to the previous
// v_j, and moves along p_i until v_i^T (residual) = 0.
//
// The nonlinear ABS idea (nonlinear.hpp) is not to wait for the end of the n steps: after step i
// the current point y_{i+1} is already better than x_k, so f and J are evaluated THERE.  One major
// iteration, or SWEEP, is
//
//     y_1 = x_k,  H_1 = I
//     for i = 1..n:
//         p_i     = H_i^T e_i                                     search vector
//         v_i     = J(y_i) p_i                                    scaling vector (orthogonal scaling)
//         alpha_i = v_i^T f(y_i) / v_i^T v_i
//         y_{i+1} = y_i - alpha_i p_i
//         H_{i+1} = H_i - H_i u_i p_i^T / (u_i^T p_i),   u_i = J(y_i)^T v_i
//     x_{k+1} = y_{n+1}
//
// Note that v_i^T f(y_i) = (1/2) dF/dp_i at y_i: each step is a Gauss-Newton step on the single
// direction p_i, started from the point reached by the previous one.  A stationary point x*
// (J^T f = 0) is a fixed point: every alpha_i is zero there, whatever the size of f(x*).
//
// ================================================================================================
// THE FIVE VARIANTS (enum LsSweep)
// ================================================================================================
// They differ only in WHERE the derivatives are taken.  "jvp" is one product J(y) d, that is one
// directional derivative of the whole vector f; an entire Jacobian costs n of them.
//
//   variant       columns used to build p_i      v_i used in the step     jvp/sweep     f/sweep
//   Frozen        J(x_k) e_i                     from the columns         n             1
//   Predicted     J(y_i) e_i                     from the columns         n             1
//   Columns       J(y_i) e_i                     from the columns         n             n
//   Refreshed     J(y_i) e_i                     J(y_i) p_i               2n - 1        n
//   Full          all of J(y_i), at every i      J(y_i) p_i               n^2           n
//
// * Frozen is ordinary Gauss-Newton, solved by implicit QR (and Levenberg-Marquardt when damped).
//   It is the reference: same code, same stopping rules, only the evaluation points change.
// * Full is the class exactly as written above.  It is far too expensive in practice; it is here
//   because the cheaper variants must be compared with something.
// * Columns is Algorithm QR-LSQ of [SH92], the implicit QR version with REDUCED COMPLEXITY.  p_i = H_i^T e_i has nonzeros only
//   in positions 1..i, so column i of J is first needed at step i: it is evaluated once, at y_i.
//   The whole sweep is then the linear implicit QR algorithm applied to the matrix whose i-th
//   column is J(y_i) e_i, just as the rows are a_i(y_i) in the nonlinear class for F(x) = 0.
// * Predicted is Columns with f(y_i) replaced by the value the linear models predict,
//        f(y_{i+1}) ~ f(y_i) - alpha_i v_i,
//   so that f is evaluated once per sweep and a sweep costs EXACTLY as much as a Gauss-Newton step.
//   The prediction error is of second order in the step, so the local rate is that of Columns.
//   (Without a user-supplied jvp, f(y_i) is needed for the differences anyway, and is used.)
// * Refreshed adds one derivative along p_i itself, so that alpha_i uses the exact slope at y_i.
//
// The projections are done in "left-looking" form, column by column.  With H_1 = I the Abaffian is
//        H_i^T = (I - p_{i-1} u_{i-1}^T / d_{i-1}) ... (I - p_1 u_1^T / d_1),    d_j = v_j^T v_j,
// and u_j^T e_i = v_j^T a_i, where a_i is the i-th column.  Applying the factors to e_i gives
//        c = v_j^T v / d_j,   v <- v - c v_j,   p <- p - c p_j        (start: v = a_i, p = e_i),
// i.e. a modified Gram-Schmidt that carries p along, so that H never has to be stored.  Repeating
// the loop is the "reprojection" of implicit_qr.hpp; it is on by default (twice is enough).
//
// ================================================================================================
// WHY MOVING THE POINT HELPS: THE LOCAL CONVERGENCE CONDITION (our derivation)
// ================================================================================================
// Let x* be a minimiser, J = J(x*) of full rank, S = sum_i f_i(x*) Hess f_i(x*).  Half the Hessian
// of F is G = J^T J + S.  Let P = (p_1..p_n) be the implicit QR vectors at x*, so that
// P^T J^T J P = D is diagonal, and put  T = P^T S P = L + E + L^T  (strictly lower, diagonal,
// strictly upper part).  To first order in the error e = P c:
//
//   Gauss-Newton:      D c_new = -T c                       (a JACOBI iteration for D + T)
//   Full, Refreshed:   (D + L) c_new = -(E + L^T) c         (a GAUSS-SEIDEL-like iteration)
//
// because step i solves for c_i using the components 1..i-1 already updated.  Consequences:
//   * F(x*) = 0 gives S = 0: both matrices vanish and convergence is quadratic; F(x*) > 0 gives
//     linear convergence.  This agrees with the statements quoted above.
//   * By the Householder-John theorem the ABS iteration converges whenever P^T G P = D + T is
//     positive definite (a proper minimiser) and M + M^T - (D + T) = D - E > 0, M = D + L, that is
//                 p_i^T S p_i < || J p_i ||^2       for i = 1..n:   n scalar conditions.
//     Gauss-Newton needs D - T positive definite, which implies those n conditions.  So wherever
//     Gauss-Newton converges locally to a proper minimiser, Full and Refreshed also do, and there
//     are minimisers that attract them and repel Gauss-Newton (one is in the tests).
//   * This is a statement about convergence, not speed.  In our random trials
//     (examples/benchmark_nonlinear_ls.cpp) the ABS rate is nearly always the smaller one, but we have
//     no proof that it must be.
// For Columns the matrix is slightly different.  With B = S P, B = Bl + Bu (strictly lower part and
// the rest), the columns seen at different points give
//                 (D + P^T Bl) c_new = -P^T Bu c.
// It equals the Refreshed one when J^T J is diagonal; in general the theorem does not cover it.
// Predicted has the same matrix as Columns.
// The function local_iteration_matrix() below returns these matrices, and the tests compare them
// with the measured derivative of one sweep.
//
// ================================================================================================
// DAMPING: LEVENBERG-MARQUARDT INSIDE THE ABS SWEEP (our addition)
// ================================================================================================
// Like Gauss-Newton, the pure method may diverge from a poor starting point.  Levenberg-Marquardt
// is Gauss-Newton on the residual vector extended with n rows,
//        fhat(y) = ( f(y) ;  sqrt(lambda) D (y - x_k) ),        D diagonal scaling > 0,
// and nothing prevents applying the ABS sweep to fhat instead: the code only appends n entries to
// the columns and to the residual.  At y = x_k the extra rows vanish, so stationary points do not
// change.  As lambda grows the steps tend to alpha_i ~ (dF/dx_i)/(2 lambda D_i^2), a short scaled
// steepest-descent step, so F decreases for lambda large enough.  A sweep that does not
// decrease F is thrown away and repeated with a larger lambda.
//
// ================================================================================================
// THE NEGLECTED TERM S (NonlinearLsOptions::second_order)
// ================================================================================================
// When F(x*) is large the slow linear rate comes from S = sum f_i Hess f_i, which all the variants above
// neglect.  A symmetric matrix B that approximates S can be learnt from the columns of J at two sweeps, as in the
// structured quasi-Newton methods (Dennis, Gay and Welsch 1981, code NL2SOL; reviewed by Luksan and Spedicato 2000):
//        e_k^T B d_k = (a_k(new point) - a_k(old point))^T f ,      d_k = the distance of the two points of column k.
// For Frozen all the d_k are equal and this is the classical condition B s = (J_+ - J)^T f_+.  For Predicted each column
// has its own points, so there is one condition for each row; that form is ours.
// Inside the sweep B enters in three places, and the ABS structure does not change:
//   * the p_i are conjugate with respect to V^T V + B:   c = (v_j^T v + p_j^T B p) / d_j ,   d_j = v_j^T v_j + p_j^T B p_j ;
//   * the slope along p_i takes into account that column k was computed at y_k and not at y_i:
//         p_i^T J(y_i)^T f(y_i)  ~  v_i^T f + sum_k p_i[k] e_k^T B (y_i - y_k) ;
//   * if some d_j is not safely positive the sweep is made without B.
// Local theory: with B = S both Frozen and Predicted have local matrix 0, that is, the linear rate disappears.
// B is used only while it predicts the change of F better than the model without it (as in NL2SOL): with a
// small residual the plain method is already fast, and a poor B would do harm.
//
// THE ORDER OF THE VARIABLES.  The first column uses the old point and the last one the newest, so the order changes the
// local rate.  We looked for a rule that finds a good order (columns of J or rows of S by size, random): the gains are small, change
// sign with the variant, and became losses on the published problems, so there is no option for it: whoever knows a better order can permute the variables
// (docs/NONLINEAR_LEAST_SQUARES.md, benchmark_nonlinear_ls part 7).  With second_order the question loses its interest.
// ================================================================================================
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "matrix.hpp"

namespace absla {

// ------------------------------------------------------------------------------------------------
// Problem definition
// ------------------------------------------------------------------------------------------------

// The residual vector f and its directional derivative.  The Jacobian is never asked for as a
// matrix: column j is simply jvp(x, e_j).
//   f(x, r)        writes f(x) into r (size m, already allocated)
//   jvp(x, d, out) writes J(x) d into out (size m).  Optional: if empty, forward differences are
//                  used.  forward_ad.hpp builds it automatically from a templated f.
struct LeastSquaresProblem {
    std::size_t m = 0, n = 0;
    std::function<void(const Vector&, Vector&)> f;
    std::function<void(const Vector&, const Vector&, Vector&)> jvp;
};

enum class LsSweep { Frozen, Predicted, Columns, Refreshed, Full };
enum class LsGlobalization {
    None,    // pure method: every sweep is accepted (Frozen = Gauss-Newton)
    Damped   // Levenberg-Marquardt damping as explained above (Frozen = Levenberg-Marquardt)
};

inline const char* to_string(LsSweep s) {
    switch (s) {
        case LsSweep::Frozen: return "Gauss-Newton (frozen)";
        case LsSweep::Predicted: return "ABS predicted";
        case LsSweep::Columns: return "ABS columns";
        case LsSweep::Refreshed: return "ABS refreshed";
        default: return "ABS full";
    }
}

enum class LsStop {
    Residual,        // ||f(x)|| <= eps_f                                          (success)
    Gradient,        // f orthogonal to every J p_i: all cosines <= gtol            (success)
    SmallReduction,  // the model predicts a relative decrease of F below ftol       (success)
    SmallStep,       // ||step|| <= xtol ||x||; success only if the cosines are <= 1e-4, or if f(x) is
                     // zero to rounding: then f is noise, and so are its cosines
    MaxIterations,
    Breakdown        // non-finite values, or no usable direction left
};
inline const char* to_string(LsStop s) {
    switch (s) {
        case LsStop::Residual: return "residual";
        case LsStop::Gradient: return "gradient";
        case LsStop::SmallReduction: return "small reduction";
        case LsStop::SmallStep: return "small step";
        case LsStop::MaxIterations: return "max iterations";
        default: return "breakdown";
    }
}

struct NonlinearLsOptions {
    // Frozen + Damped = Levenberg-Marquardt.  It is the default because it is the most reliable far from the solution: of
    // the 62 problems of benchmark_large_ls (n = 100) it solves 56, Predicted 48.  Predicted costs the same per sweep and
    // is worth trying when the residual at the minimum is large and second_order is off.
    LsSweep sweep = LsSweep::Frozen;
    LsGlobalization globalization = LsGlobalization::Damped;
    bool second_order = false;  // learn the term S (Frozen and Predicted with a jvp only); see the header
    bool reproject = true;      // second Gram-Schmidt pass (same x in exact arithmetic)
    // Column i is skipped in this sweep when ||v_i|| <= dep_tol ||a_i|| (numerically dependent).
    double dep_tol = 1e-12;
    double eps_f = 1e-14;       // on ||f(x)||
    double gtol = 1e-10;        // on max_i |v_i^T f| / (||v_i|| ||f||), measured during the sweep
    double ftol = 1e-15;        // on the predicted relative reduction of F
    double xtol = 1e-14;        // on ||x_{k+1} - x_k|| / ||x_k||
    int max_iter = 200;         // sweeps, rejected ones included
    double lambda0 = 1e-3;      // initial damping (relative: D holds the column norms of J)
    double fd_rel_step = 1.4901161193847656e-08;  // sqrt(eps), used only without jvp
    bool keep_iterates = false;
};

struct NonlinearLsStats {
    int sweeps = 0;                 // all sweeps, including rejected ones
    int rejected = 0;               // sweeps thrown away by the damping strategy
    long long f_evals = 0;          // evaluations of the whole vector f (finite differences included)
    long long jvps = 0;             // directional derivatives of the whole vector f
    long long multiplications = 0;  // estimated multiplications of the linear algebra
    long long dependent_columns = 0;
    int corrected = 0;              // sweeps made with the approximation B of S
    double seconds = 0.0;
};

struct NonlinearLsResult {
    Vector x;
    double F = 0.0;                 // f(x)^T f(x)  (no factor 1/2)
    double max_cosine = 0.0;        // last value of the quantity compared with gtol
    double lambda = 0.0;            // final damping
    bool converged = false;
    LsStop stop = LsStop::MaxIterations;
    std::vector<double> history;    // F(x_0), F(x_1), ... accepted points only
    std::vector<Vector> iterates;   // the points themselves, if keep_iterates
    NonlinearLsStats stats;
};

namespace detail_nls {

// Counts evaluations and hides the choice between exact and finite-difference derivatives.
struct Evaluator {
    const LeastSquaresProblem& prob;
    double fd_step;
    NonlinearLsStats& st;
    Vector xh, fh;  // work space for finite differences

    void f(const Vector& x, Vector& r) {
        ++st.f_evals;
        prob.f(x, r);
    }
    // out[0..m-1] = J(x) d.  fx must be f(x) (used only by finite differences).
    void jvp(const Vector& x, const Vector& d, const Vector& fx, Vector& out) {
        ++st.jvps;
        out.resize(prob.m);
        if (prob.jvp) {
            prob.jvp(x, d, out);
            return;
        }
        // Forward difference; the step is relative to the components of x that d really moves.
        double dmax = 0.0, scale = 0.0;
        for (std::size_t j = 0; j < d.size(); ++j) {
            dmax = std::max(dmax, std::fabs(d[j]));
            if (d[j] != 0.0) scale = std::max(scale, std::fabs(x[j]));
        }
        if (dmax == 0.0) { std::fill(out.begin(), out.end(), 0.0); return; }
        const double h = fd_step * (scale > 0.0 ? scale : 1.0) / dmax;
        xh = x;
        for (std::size_t j = 0; j < d.size(); ++j) xh[j] += h * d[j];
        fh.resize(prob.m);
        f(xh, fh);
        for (std::size_t i = 0; i < prob.m; ++i) out[i] = (fh[i] - fx[i]) / h;
    }
};

inline bool all_finite(const Vector& v) {
    for (double t : v) if (!std::isfinite(t)) return false;
    return true;
}

struct SweepOutcome {
    bool ok = true;          // false: a non-finite number appeared
    Vector y, fy;            // y_{n+1} and f(y_{n+1})
    double decrease = 0.0;   // sum alpha_i^2 v_i^T v_i: decrease of ||fhat||^2 seen by the models
    double max_cosine = 0.0; // max_i |v_i^T f(y_i)| / (||v_i|| ||f(y_i)||), without the extra rows
    std::size_t used = 0;    // directions actually used
    Vector D;                // column scaling after this sweep
    Vector column_norm;      // ||a_k|| of the columns computed in this sweep
    bool corrected = false;  // B was used
    double F_plain = 0.0, F_corrected = 0.0;   // F at the end of the sweep, as predicted without and with B
};

// The approximation B of S = sum f_i Hess f_i, and what is needed to learn it.
struct SecondOrder {
    bool active = false;             // use B in the next sweep
    bool learnt = false;             // Frozen: the columns of the present point have already been used
    Matrix B;
    std::vector<Vector> column, point;   // k-th: column k of J and the point y_k where it was computed, last accepted sweep
    std::vector<Vector> new_column, new_point;                // the same for the sweep in progress

    // One condition for each row:  e_k^T B d_k = (new column - old column)^T f.  Rows corrected as in Broyden's method, then
    // the matrix is made symmetric; twice, because the second operation spoils the first.
    void learn(const Vector& f) {
        const std::size_t n = new_column.size(), m = f.size();
        if (B.rows != n) B = Matrix(n, n);
        if (column.size() == n) {
            Vector y(n), size(n);
            std::vector<Vector> d(n, Vector(n));
            double sy = 0, sBs = 0;
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t r = 0; r < m; ++r) y[k] += (new_column[k][r] - column[k][r]) * f[r];
                for (std::size_t j = 0; j < n; ++j) d[k][j] = new_point[k][j] - point[k][j];
                size[k] = dot(d[k], d[k]);
                sy += d[k][k] * y[k];
                sBs += d[k][k] * dot(B.row(k), d[k].data(), n);
            }
            // Sizing: S shrinks with f, and an old B may be too large.
            const double t = sBs != 0 ? std::min(std::fabs(sy / sBs), 1.0) : 1.0;
            for (double& v : B.data) v *= t;
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t k = 0; k < n; ++k) {
                    if (!(size[k] > 0)) continue;
                    const double c = (y[k] - dot(B.row(k), d[k].data(), n)) / size[k];
                    for (std::size_t j = 0; j < n; ++j) B(k, j) += c * d[k][j];
                }
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < i; ++j) B(i, j) = B(j, i) = 0.5 * (B(i, j) + B(j, i));
            }
            for (double v : B.data) if (!std::isfinite(v)) { B = Matrix(n, n); break; }
        }
        column = new_column;
        point = new_point;
    }
};

// ------------------------------------------------------------------------------------------------
// ONE SWEEP from x, with fx = f(x).  lambda = 0 is the pure method.
// `D` is the current scaling (largest column norms met so far); the updated one is returned, so
// that a rejected sweep, which may have visited absurd points, leaves no trace.
// `cache` holds the columns J(x) e_j for the Frozen variant: they stay valid when a sweep is
// rejected and repeated from the same x (empty = not computed yet).
// ------------------------------------------------------------------------------------------------
inline SweepOutcome sweep(Evaluator& ev, const NonlinearLsOptions& opt, const Vector& x,
                          const Vector& fx, double lambda, const Vector& D,
                          std::vector<Vector>& cache, SecondOrder* second = nullptr) {
    const std::size_t m = ev.prob.m, n = ev.prob.n;
    const std::size_t M = lambda > 0.0 ? m + n : m;   // length of the (possibly extended) columns
    const double sl = std::sqrt(lambda);
    const bool frozen = opt.sweep == LsSweep::Frozen, full = opt.sweep == LsSweep::Full;
    // Does the residual follow the linear models, instead of being evaluated at every y_i?
    const bool linear = frozen || (opt.sweep == LsSweep::Predicted && ev.prob.jvp);

    SweepOutcome out;
    out.y = x;
    out.fy = fx;
    out.D = D;
    out.column_norm.assign(n, 0.0);
    Vector& y = out.y;
    Vector rhat(M, 0.0);     // extended residual at y (exact, or predicted by the linear models)
    std::copy(fx.begin(), fx.end(), rhat.begin());

    std::vector<Vector> P, V;            // search and scaling vectors of the sweep
    Vector vv;                           // vv[j] = v_j^T v_j
    std::vector<Vector> h;               // Full only: h[k] = H_i^T e_k for the columns still to do
    if (full) {
        h.assign(n, Vector(n, 0.0));
        for (std::size_t k = 0; k < n; ++k) h[k][k] = 1.0;
    }
    std::vector<Vector> acol(full ? n : 0);   // Full only: every column of J(y_i), extended
    Vector a, v(M), p(n), e(n, 0.0);

    // For Frozen every column belongs to x: evaluate them all before y starts moving.
    if (frozen && cache.empty()) {
        for (std::size_t k = 0; k < n; ++k) {
            e[k] = 1.0;
            Vector c;
            ev.jvp(x, e, fx, c);
            e[k] = 0.0;
            cache.push_back(std::move(c));
        }
    }
    if (frozen && second && !second->learnt) {       // here the condition on B is known before the step
        second->new_column = cache;
        second->new_point.assign(n, x);
        second->learn(fx);
        second->learnt = true;
    }
    // Second-order term: Bp[j] = B p_j, By = B (y - x), Byk[k] = its k-th entry when column k was computed.
    const bool correct = second && second->active;
    out.corrected = correct;
    std::vector<Vector> Bp;
    Vector bp(correct ? n : 0), By(correct ? n : 0), Byk(correct ? n : 0);
    if (second) second->new_column.assign(n, {}), second->new_point.assign(n, {});
    // Evaluates column k of J at the current point and extends it with the damping row
    // sqrt(lambda) D_k e_k.  `first` marks the first time the column is seen in this sweep: only
    // then may D_k change, so that the extended problem stays the same during the sweep.
    auto column = [&](std::size_t k, bool first, Vector& c) {
        if (frozen) {
            c = cache[k];                // computed at x, before the first step
        } else {
            e[k] = 1.0;
            ev.jvp(y, e, out.fy, c);
            e[k] = 0.0;
        }
        if (second) second->new_column[k] = c, second->new_point[k] = frozen ? x : y;
        if (correct) Byk[k] = frozen ? 0.0 : By[k];
        if (first) {
            const double cn = norm(c.data(), m);
            if (std::isfinite(cn)) out.D[k] = std::max(out.D[k], cn);
            out.column_norm[k] = cn;
        }
        c.resize(M, 0.0);
        for (std::size_t i = m; i < M; ++i) c[i] = 0.0;
        if (M > m) c[m + k] = sl * (out.D[k] > 0.0 ? out.D[k] : 1.0);
    };
    // v <- J(y) p extended with sqrt(lambda) D p.
    auto refresh = [&]() {
        ev.jvp(y, p, out.fy, v);
        v.resize(M, 0.0);
        for (std::size_t j = 0; j < n && M > m; ++j)
            v[m + j] = sl * (out.D[j] > 0.0 ? out.D[j] : 1.0) * p[j];
    };

    for (std::size_t i = 0; i < n; ++i) {
        // ---- search vector p_i = H_i^T e_i and scaling vector v_i -------------------------------
        double anorm;                    // norm of the unprojected column, for the dependence test
        if (full) {
            for (std::size_t k = 0; k < n; ++k) column(k, i == 0, acol[k]);
            anorm = norm(acol[i]);
            p = h[i];
            // v = J(y_i) p, from the columns just computed
            std::fill(v.begin(), v.end(), 0.0);
            for (std::size_t k = 0; k <= i; ++k)
                for (std::size_t r = 0; r < M; ++r) v[r] += p[k] * acol[k][r];
            ev.st.multiplications += static_cast<long long>(M * (i + 1));
        } else {
            column(i, true, a);
            anorm = norm(a);
            std::fill(p.begin(), p.end(), 0.0);
            p[i] = 1.0;
            v = a;
            const int passes = opt.reproject ? 2 : 1;
            for (int pass = 0; pass < passes; ++pass)
                for (std::size_t j = 0; j < V.size(); ++j) {
                    double c = dot(V[j], v);
                    if (correct) c += dot(Bp[j], p);
                    c /= vv[j];
                    for (std::size_t r = 0; r < M; ++r) v[r] -= c * V[j][r];
                    for (std::size_t r = 0; r < n; ++r) p[r] -= c * P[j][r];
                }
            ev.st.multiplications += static_cast<long long>(passes * V.size() * (2 * M + n));
        }
        if (!all_finite(v) || !all_finite(p)) { out.ok = false; return out; }
        // Dependent column: J p_i = 0 to rounding, so p_i gives no information on F; skip it.
        if (norm(v) <= opt.dep_tol * anorm || anorm == 0.0) {
            ++ev.st.dependent_columns;
            continue;
        }
        // For i = 0 (more generally when p = e_i) v is already the derivative along p at y_i.
        if (opt.sweep == LsSweep::Refreshed && !V.empty()) refresh();
        double d = dot(v, v);
        if (correct) {
            bp = matvec(second->B, p);
            const double extra = dot(p, bp);
            if (!(d + extra > 1e-3 * d)) {           // V^T V + B is not safely positive: this sweep without B
                second->active = false;
                return sweep(ev, opt, x, fx, lambda, D, cache, second);
            }
            d += extra;
            ev.st.multiplications += static_cast<long long>(n * n + n);
        }
        if (!std::isfinite(d)) { out.ok = false; return out; }
        if (d == 0.0) { ++ev.st.dependent_columns; continue; }

        // ---- the step: v_i^T (fhat(y_i) + v_i t) = 0 ---------------------------------------------
        // Optimality measure: the slope of F along p_i, normalised to a cosine.  The damping rows
        // are left out, because it is F, not the damped function, that must be stationary.
        double shift = 0.0;                                      // sum_k p[k] e_k^T B (y - y_k)
        if (correct) for (std::size_t k = 0; k < n; ++k) shift += p[k] * (By[k] - Byk[k]);
        const double fn = norm(rhat.data(), m), vn = norm(v.data(), m);
        if (fn > 0.0 && vn > 0.0)
            out.max_cosine = std::max(out.max_cosine, std::fabs(dot(v.data(), rhat.data(), m) + shift) / (fn * vn));
        const double alpha = (dot(v, rhat) + shift) / d;
        out.decrease += alpha * alpha * d;
        ++out.used;
        ev.st.multiplications += static_cast<long long>(5 * M);
        if (alpha != 0.0) {
            for (std::size_t j = 0; j < n; ++j) y[j] -= alpha * p[j];
            for (std::size_t j = 0; j < bp.size(); ++j) By[j] -= alpha * bp[j];
            if (!all_finite(y)) { out.ok = false; return out; }
            if (linear) {
                // f is not looked at again before the end of the sweep: update the prediction.
                for (std::size_t r = 0; r < M; ++r) rhat[r] -= alpha * v[r];
            } else {
                ev.f(y, out.fy);
                if (!all_finite(out.fy)) { out.ok = false; return out; }
                std::copy(out.fy.begin(), out.fy.end(), rhat.begin());
                for (std::size_t j = 0; j < n && M > m; ++j)
                    rhat[m + j] = sl * (out.D[j] > 0.0 ? out.D[j] : 1.0) * (y[j] - x[j]);
            }
        }

        // ---- projection data for the next columns ----------------------------------------------
        if (full) {
            // u = J(y_i)^T v (extended), then h_k <- h_k - (u^T h_k / u^T p) p for k > i.
            Vector u(n);
            for (std::size_t k = 0; k < n; ++k) u[k] = dot(acol[k], v);
            const double up = dot(u, p);
            for (std::size_t k = i + 1; k < n; ++k) {
                const double c = dot(u, h[k]) / up;
                for (std::size_t j = 0; j <= i; ++j) h[k][j] -= c * p[j];
            }
            ev.st.multiplications += static_cast<long long>(n * M + (n - i) * (n + i));
        } else {
            P.push_back(p);
            V.push_back(v);
            if (correct) Bp.push_back(bp);
            vv.push_back(d);
        }
    }
    if (second) {
        // F(x + s) ~ ||f + sum_k s_k a_k(y_k)||^2 + s^T S s - 2 sum_k s_k e_k^T S (y_k - x), to second order in s.
        out.F_plain = out.F_corrected = dot(rhat.data(), rhat.data(), m);
        if (second->B.rows == n) {
            Vector step(n);
            for (std::size_t k = 0; k < n; ++k) step[k] = y[k] - x[k];
            out.F_corrected += dot(step, matvec(second->B, step));
            for (std::size_t k = 0; k < n; ++k) {
                double t = 0.0;
                for (std::size_t j = 0; j < n; ++j) t += second->B(k, j) * (second->new_point[k][j] - x[j]);
                out.F_corrected -= 2 * step[k] * t;
            }
        }
    }
    if (linear) {
        ev.f(y, out.fy);
        if (!all_finite(out.fy)) out.ok = false;
    }
    return out;
}

}  // namespace detail_nls

// ------------------------------------------------------------------------------------------------
// The solver.
//     NonlinearLsResult r = solve_nonlinear_least_squares(problem, x0);
// By default: Levenberg-Marquardt (opt.sweep = LsSweep::Frozen, damped); with globalization = None it is
// Gauss-Newton.  The ABS sweeps are chosen with opt.sweep, for example LsSweep::Predicted.
// ------------------------------------------------------------------------------------------------
inline NonlinearLsResult solve_nonlinear_least_squares(const LeastSquaresProblem& prob, Vector x0,
                                                       const NonlinearLsOptions& opt = {}) {
    using namespace detail_nls;
    if (prob.n == 0 || prob.m == 0 || x0.size() != prob.n || !prob.f)
        throw std::invalid_argument("solve_nonlinear_least_squares: inconsistent problem / starting point");
    const auto t0 = std::chrono::steady_clock::now();
    const bool damped = opt.globalization == LsGlobalization::Damped;

    NonlinearLsResult res;
    Evaluator ev{prob, opt.fd_rel_step, res.stats, {}, {}};
    Vector x = std::move(x0), fx(prob.m);
    ev.f(x, fx);
    double F = dot(fx, fx);
    res.history.push_back(F);
    if (opt.keep_iterates) res.iterates.push_back(x);

    double lambda = damped ? opt.lambda0 : 0.0, nu = 4.0;   // nu: growth factor after a rejection
    Vector D(prob.n, 0.0);
    std::vector<Vector> cache;
    // The correction needs the columns of J at known points and f at the end of the sweep.
    const bool learn = opt.second_order && (opt.sweep == LsSweep::Frozen || (opt.sweep == LsSweep::Predicted && prob.jvp));
    SecondOrder second;
    bool switched = false;
    // sum_k ||a_k|| |x_k|: a relative change eps of the x_k changes f by up to eps times this quantity, so below
    // that level the computed f(x) cannot be told from zero.  A few operations inside f give the factor 10.
    double sensitivity = 0.0;

    auto finish = [&](LsStop s) {
        res.stop = s;
        res.converged = s == LsStop::Residual || s == LsStop::Gradient || s == LsStop::SmallReduction ||
                        (s == LsStop::SmallStep &&
                         (res.max_cosine <= 1e-4 ||
                          std::sqrt(F) <= 10.0 * std::numeric_limits<double>::epsilon() * sensitivity));
        res.x = x;
        res.F = F;
        res.lambda = lambda;
        res.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    if (!std::isfinite(F)) return finish(LsStop::Breakdown);
    if (std::sqrt(F) <= opt.eps_f) return finish(LsStop::Residual);

    while (res.stats.sweeps < opt.max_iter) {
        SweepOutcome s = sweep(ev, opt, x, fx, lambda, D, cache, learn ? &second : nullptr);
        ++res.stats.sweeps;
        res.stats.corrected += s.corrected;
        const double Fnew = s.ok ? dot(s.fy, s.fy) : std::numeric_limits<double>::infinity();
        if (s.ok && s.used == 0) return finish(LsStop::Breakdown);   // J(x) is zero
        if (s.ok) {
            res.max_cosine = s.max_cosine;
            sensitivity = 0.0;
            for (std::size_t j = 0; j < prob.n; ++j) sensitivity += s.column_norm[j] * std::fabs(x[j]);
        }

        // Size of the step, and the decrease of F promised by the linear models.  s.decrease refers
        // to the extended vector; the part lambda ||D step||^2 left in the extra rows is added back.
        double step2 = 0.0, extra = 0.0;
        for (std::size_t j = 0; j < prob.n; ++j) {
            const double t = s.y[j] - x[j], dj = s.D[j] > 0.0 ? s.D[j] : 1.0;
            step2 += t * t;
            extra += lambda * dj * dj * t * t;
        }
        const double predicted = s.decrease + extra;
        const double ratio = predicted > 0.0 ? (F - Fnew) / predicted : 0.0;
        const bool accept = s.ok && std::isfinite(Fnew) && (!damped || (Fnew < F && ratio > 1e-4));

        // Convergence tests that do not depend on acceptance: near a minimiser the decrease of F is
        // below rounding error, so a good point could be "rejected" for ever.
        LsStop why = LsStop::MaxIterations;
        bool stop = false;
        if (s.ok) {
            if (s.max_cosine <= opt.gtol) { why = LsStop::Gradient; stop = true; }
            else if (predicted <= opt.ftol * F && lambda <= 1.0) { why = LsStop::SmallReduction; stop = true; }
            else if (std::sqrt(step2) <= opt.xtol * norm(x)) { why = LsStop::SmallStep; stop = true; }
        }
        if (learn && s.ok && std::isfinite(Fnew)) {
            const bool before = second.active;
            second.active = std::fabs(Fnew - s.F_corrected) < std::fabs(Fnew - s.F_plain);
            // Rejected with a model that turned out to be the worse one: try the other before increasing the damping.
            if (!accept && !stop && before != second.active && s.corrected == before) {
                ++res.stats.rejected;
                if (switched) lambda = std::max(lambda * nu, 1e-6), nu *= 2.0;
                switched = true;
                continue;
            }
            if (accept) {
                switched = false;
                if (opt.sweep == LsSweep::Predicted) second.learn(fx);
                second.learnt = false;
            }
        }
        if (accept) {
            x = std::move(s.y);
            fx = std::move(s.fy);
            F = Fnew;
            D = std::move(s.D);
            cache.clear();                    // the Jacobian at the old point is useless now
            res.history.push_back(F);
            if (opt.keep_iterates) res.iterates.push_back(x);
            if (std::sqrt(F) <= opt.eps_f) return finish(LsStop::Residual);
            // Damping: relax quickly when the models are good, so that the fast local convergence of
            // the pure method is recovered; tighten a little when they are poor.
            if (damped) {
                if (ratio > 0.75) lambda /= 10.0;
                else if (ratio < 0.25) lambda *= 2.0;
                if (lambda < 1e-15) lambda = 0.0;
                nu = 4.0;
            }
        } else if (!stop) {
            if (!damped) return finish(LsStop::Breakdown);
            ++res.stats.rejected;
            lambda = std::max(lambda * nu, 1e-6);
            nu *= 2.0;
            if (!std::isfinite(lambda)) return finish(LsStop::Breakdown);
        }
        if (stop) return finish(why);
    }
    return finish(LsStop::MaxIterations);
}

// ------------------------------------------------------------------------------------------------
// LOCAL ITERATION MATRIX: the matrix K with  x_{k+1} - x* = K (x_k - x*) + O(||x_k - x*||^2)  for the
// pure (undamped) method, from J = J(x*) and S = sum f_i(x*) Hess f_i(x*).  Its spectral radius is
// the asymptotic linear rate: < 1 means local convergence, 0 means quadratic.  See the header for
// the formulas.  Useful to understand a problem and used by the tests; the solver never needs it.
// ------------------------------------------------------------------------------------------------
inline Matrix local_iteration_matrix(const Matrix& J, const Matrix& S, LsSweep variant) {
    const std::size_t m = J.rows, n = J.cols;
    if (S.rows != n || S.cols != n) throw std::invalid_argument("local_iteration_matrix: S must be n x n");
    // Implicit QR on J: V = J P with orthogonal columns, P unit upper triangular.
    Matrix P = Matrix::identity(n), V = J;
    Vector D(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t j = 0; j < i; ++j) {
                double c = 0.0;
                for (std::size_t r = 0; r < m; ++r) c += V(r, j) * V(r, i);
                c /= D[j];
                for (std::size_t r = 0; r < m; ++r) V(r, i) -= c * V(r, j);
                for (std::size_t r = 0; r < n; ++r) P(r, i) -= c * P(r, j);
            }
        D[i] = 0.0;
        for (std::size_t r = 0; r < m; ++r) D[i] += V(r, i) * V(r, i);
        if (D[i] == 0.0) throw std::invalid_argument("local_iteration_matrix: J must have full column rank");
    }
    const Matrix SP = matmul(S, P), Pt = transpose(P);
    // left * c_new = -right * c.  All three "left" matrices are lower triangular.
    Matrix left(n, n), right(n, n);
    if (variant == LsSweep::Columns || variant == LsSweep::Predicted) {
        Matrix Bl(n, n), Bu(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) (j < i ? Bl : Bu)(i, j) = SP(i, j);
        left = matmul(Pt, Bl);
        right = matmul(Pt, Bu);
    } else {
        const Matrix T = matmul(Pt, SP);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                (j < i && variant != LsSweep::Frozen ? left : right)(i, j) = T(i, j);
    }
    for (std::size_t i = 0; i < n; ++i) left(i, i) += D[i];
    // C = -left^{-1} right by forward substitution, then K = P C P^{-1} (P unit upper triangular).
    Matrix C(n, n);
    for (std::size_t col = 0; col < n; ++col)
        for (std::size_t i = 0; i < n; ++i) {
            double s = -right(i, col);
            for (std::size_t j = 0; j < i; ++j) s -= left(i, j) * C(j, col);
            C(i, col) = s / left(i, i);
        }
    Matrix K = matmul(P, C);
    for (std::size_t i = 0; i < n; ++i)          // solve K_new P = K, column by column
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t l = 0; l < j; ++l) K(i, j) -= K(i, l) * P(l, j);
    return K;
}

}  // namespace absla
