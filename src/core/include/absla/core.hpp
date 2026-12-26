// core.hpp - the GENERAL (scaled) ABS CLASS, written once, with every choice left to the user.
//
// =============================================================================================
// WHAT ARE "ABS METHODS"?  (plain-language introduction)
// =============================================================================================
// We want to solve a linear system  A x = b  (m equations, n unknowns).  ABS methods, named
// after Abaffy, Broyden and Spedicato (1984), solve it by processing the equations ONE AT A TIME:
//
//   * x_i  is a solution of the first (i-1) equations (equations "already satisfied").
//   * H_i  is an n x n matrix, the "Abaffian" (also "Egervarian", after Egervary who invented the
//     rank-reducing update behind it).  It remembers which directions are still FREE, i.e.
//     which vectors p can be added to x_i WITHOUT breaking the equations already satisfied.
//     Mathematically:  H_i annihilates the previous rows,  H_i a_j = 0  for j < i, so every
//     vector of the form  H_i^T z  keeps the previous equations true.
//   * To satisfy equation i we move x_i along a "search direction" p_i = H_i^T z_i (z_i is a free
//     parameter) by exactly the amount that fixes equation i, then we update H_i -> H_{i+1} so
//     that it also forgets equation i.
//
// After m steps x_{m+1} solves the whole system (if it is compatible), and the rows of H_{m+1}
// span the null space of A, so  x_{m+1} + H_{m+1}^T q  is the GENERAL solution (q arbitrary).
//
// The recipe has free parameters, and each choice gives a different, famous method:
//
//        H_1   starting matrix (default: the identity I)
//        z_i   chooses the search direction  p_i = H_i^T z_i
//        w_i   chooses how H is updated
//        v_i   "scaling" vector: instead of equation a_i^T x = b_i we impose v_i^T (A x - b) = 0
//              (v_i = e_i, the i-th unit vector, is the "basic" class: plain equations)
//
//   v_i = e_i, z_i = w_i = e_i        implicit LU   (Gaussian elimination in disguise)
//   v_i = e_i, z_i = w_i = a_i        Huang  (Gram-Schmidt on the rows -> minimum-norm solution)
//   v_i = p_i                         conjugate-direction methods (Cholesky, conjugate gradients)
//   v_i = A p_i                       orthogonally scaled methods (QR, GMRES, least squares)
//   v_i = A^{-T} p_i                  optimally stable methods (Gram-Schmidt, Craig)
//
// This file contains the ONE engine, solve_generic(), that runs the recipe for ANY choice of
// parameters (supplied as small C++ functions).  The named methods are in subclasses.hpp.
//
// THE EXACT RECIPE (what solve_generic does at step i; "scaled ABS algorithm")
//   (B) r_i = A x_i - b          residual of the whole system
//       u_i = A^T v_i            (for v_i = e_i this is just the i-th row a_i)
//       s_i = H_i u_i            "how much of equation i is NOT yet implied by the previous ones"
//       tau_i = v_i^T r_i        how much equation i is violated by x_i
//       if s_i = 0:  equation i is a combination of the previous ones:
//                      tau_i = 0  -> redundant, skip it (x and H unchanged)
//                      tau_i != 0 -> the system has NO solution, stop
//   (C) p_i = H_i^T z_i                      (needs  z_i^T s_i != 0)
//       x_{i+1} = x_i - alpha_i p_i,   alpha_i = tau_i / (u_i^T p_i)
//   (E) H_{i+1} = H_i - s_i (H_i^T w_i)^T / (w_i^T s_i)        (needs  w_i^T s_i != 0)
//
// Reference: Abaffy, Broyden, Spedicato, Numer. Math. 45 (1984) 361-376;
//            Abaffy, Spedicato, Ann. Inst. Stat. Math. 42 (1990) 187-201;
//            Spedicato et al., CEJOR 18 (2010) 73-95  (see papers/LITERATURE.md).
// =============================================================================================
#pragma once
#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "level2.hpp"
#include "matrix.hpp"

namespace absla {

// ---------------------------------------------------------------------------------------------
// Numerical options shared by all solvers.
// ---------------------------------------------------------------------------------------------
struct Options {
    // Zero test for  s_i = H_i A^T v_i :  the equation is declared DEPENDENT on the previous
    // ones when  ||s_i|| <= dep_tol * ||A^T v_i||.  (The papers use "machine precision" level
    // tolerances; this is the main knob to decide the numerical rank of A.)
    double dep_tol = 1e-10;   // use absla::auto_tol for an adaptive value (see matrix.hpp)

    // A dependent equation must also be COMPATIBLE: its residual must be (numerically) zero,
    // |tau_i| <= res_tol * scale, where scale measures the size of the terms in the equation.
    // Otherwise the system has no solution.
    double res_tol = 1e-8;

    // "Reprojection" (a trick from the ABS literature that greatly improves accuracy):
    // in exact arithmetic H_i is idempotent (H_i H_i = H_i) when H_1 = I, hence
    //     H q = H (H q)    and    H^T q = H^T (H^T q)
    // but in floating point applying H once more removes rounding errors from the directions
    // that H should have annihilated (Broyden 1985).  0 = off, 1 = one extra product (usually
    // enough), 2 = two.  Only valid when H_1 = I.
    int reprojections = 0;

    // ADAPTIVE reprojection ("twice is enough", Kahan and Parlett; for conjugate directions Abaffy 2016, 2017 and
    // Abaffy, Moriggia 2024): the extra product is done only when the first one removed a large part of the vector, since
    // only then its rounding errors became relatively large.  0 = off; otherwise kappa >= 1.2 (the papers use 1.25 and
    // 100), and `reprojections` is ignored.  The rule, with q' = H q, q'' = H q' and mu a squared length:
    //     mu(q')  > mu(q) / kappa     accept q'                              (case 1)
    //     mu(q'') >= mu(q') / kappa   accept q''                             (case 2)
    //     otherwise                   q is in the span of the vectors already treated: 0   (case 3)
    // The smaller kappa, the more often the product is repeated.  mu(q) is q^T q, but for the search direction of the
    // methods with v_i = p_i or v_i = A p_i it is v(q)^T A q, i.e. q^T A q or ||A q||^2: with w_i = z_i these are the lengths
    // for which H^T is an orthogonal projection, and in q^T q the vector may not shrink at all.  With an unrelated w_i
    // (a row of A, for instance) the projection is oblique and the rule can miss a loss of accuracy: there use
    // reprojections = 1.  See docs/REPROJECTION.md.
    double reproject_kappa = 0.0;
};

namespace detail {
inline void check_kappa(double kappa) {
    if (kappa != 0.0 && !(kappa >= 1.2)) throw std::invalid_argument("absla: reproject_kappa must be 0 or >= 1.2");
}
// The three cases above.  q1 = first projection, mu0 = mu(q), project(q1) = the second one.  Returns the products added.
template <class Project, class Measure>
int twice_is_enough(double kappa, double mu0, Vector& q1, const Project& project, const Measure& mu, bool zero_if_dependent) {
    const double mu1 = mu(q1);
    if (mu1 > mu0 / kappa) return 0;
    Vector q2 = project(q1);
    if (mu(q2) >= mu1 / kappa || !zero_if_dependent) q1 = std::move(q2);
    else std::fill(q1.begin(), q1.end(), 0.0);
    return 1;
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// The information given to the user-supplied parameter functions at every step.  Functions can
// look at ANY of it (e.g. a pivoting rule can read s, a conjugate-gradient rule reads r).
// ---------------------------------------------------------------------------------------------
struct State {
    std::size_t i;        // index of the equation being processed, 0-based (also the index of v_i)
    std::size_t executed; // how many steps were already EXECUTED (redundant equations are skipped,
                          // so executed <= i); handy for "use the next unit vector" rules
    const Matrix& A;      // the system matrix
    const Vector& b;      // the right-hand side
    const Matrix& H;      // current Abaffian H_i  (n x n)
    const Vector& x;      // current iterate x_i
    const Vector& r;      // current residual  A x_i - b  (length m)
    const Vector& s;      // s_i = H_i A^T v_i   (EMPTY when not available yet, see v_depends_on_p)
    const Vector& p;      // search direction p_i (EMPTY when not computed yet)
};

// A parameter is a function that returns a vector computed from the current State.
using ParamFn = std::function<Vector(const State&)>;

// ---------------------------------------------------------------------------------------------
// The choice of parameters = the choice of algorithm.
// ---------------------------------------------------------------------------------------------
struct Parameters {
    Matrix H1;   // starting Abaffian H_1 (n x n, nonsingular).  Empty (default) means the identity.
    ParamFn v;   // scaling vector v_i in R^m.  Empty (default) means v_i = e_i ("basic class").
    ParamFn z;   // REQUIRED: z_i in R^n, the search direction is p_i = H_i^T z_i.
    ParamFn w;   // w_i in R^n controlling the update of H.  Empty (default) means w_i = z_i.

    // Some methods need v_i to depend on the search direction (v_i = p_i or v_i = A p_i).  Then
    // the engine must compute p_i FIRST, so z_i cannot use s_i.  Set this to true for those.
    bool v_depends_on_p = false;

    // Called once at the start of every solve; lets a stateful parameter (e.g. a pivoting rule
    // remembering the columns already used) reset itself so the same Parameters can be reused.
    std::function<void()> on_start;

    // Does any parameter function read State::r (the full residual A x - b)?  Computing r costs
    // O(m n) per step, which dominates the LIMITED-MEMORY engine for m << n.  Ready-made
    // parameter sets that never read r set this to false; leave it true for your own lambdas
    // unless you are sure (State::r is then EMPTY in solve_limited_memory).
    bool uses_residual = true;

    std::string name = "custom";
};

// ---------------------------------------------------------------------------------------------
// What solve_generic returns.
// ---------------------------------------------------------------------------------------------
struct GenericResult {
    Vector x;                                  // the computed solution x_{m+1}
    std::size_t rank = 0;                      // number of independent equations processed
    std::vector<std::size_t> dependent_steps;  // steps skipped because redundant (and compatible)
    bool compatible = true;                    // false if an inconsistent equation was found
    std::size_t failed_step = 0;               // step where we stopped (incompatible / breakdown)
    bool breakdown = false;                    // a parameter condition (z^T s != 0 ...) failed
    std::string message;                       // human-readable reason for incompatible/breakdown
    std::size_t reprojected = 0;               // products repeated by the adaptive rule (Options::reproject_kappa)

    Matrix H;                    // final Abaffian H_{m+1}; its rows span Null(A)  (see below)
    std::vector<Vector> P;       // the search directions p_i actually used (one per independent step)
    std::vector<Vector> V;       // the scaling vectors v_i actually used
    std::vector<Vector> U;       // U[t] = A^T v_t  (stored because refinement and checks need it)

    // The GENERAL SOLUTION of A x = b is  x + H^T q  for ANY q in R^n: because the rows of the
    // final H lie in the null space of A, adding H^T q never breaks the equations.
    Vector with_null_component(const Vector& q) const {
        Vector out = x;
        for (std::size_t k = 0; k < H.rows; ++k) {
            const double qk = q[k];
            if (qk == 0.0) continue;
            for (std::size_t c = 0; c < H.cols; ++c) out[c] += qk * H(k, c);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
// solve_generic: the ABS engine.
//   A, b        the system
//   prm         the parameters (algorithm) -- see subclasses.hpp for ready-made ones
//   opt         tolerances and reprojection
//   x0          starting point x_1 (default zero).  With x0 = 0 the Huang-type methods return the
//               solution of MINIMUM Euclidean norm.
//   max_steps   stop after this many executed steps (default: process all m equations).  Used by
//               least-squares methods (n steps) and by tests that look at intermediate iterates.
// This is a clarity-first reference implementation: the Abaffian is stored as a dense n x n
// matrix, so a step costs O(n^2).  Faster compact forms live in implicit_lx.hpp.
// ---------------------------------------------------------------------------------------------
inline GenericResult solve_generic(const Matrix& A, const Vector& b, const Parameters& prm,
                                   Options opt = {}, Vector x0 = {}, std::size_t max_steps = 0) {
    const std::size_t m = A.rows, n = A.cols;
    opt.dep_tol = resolve_tol(opt.dep_tol, m, n);   // negative (auto_tol) -> adaptive value
    if (b.size() != m) throw std::invalid_argument("absla::solve_generic: size of b != rows of A");
    if (!prm.z) throw std::invalid_argument("absla::solve_generic: parameter z is required");
    detail::check_kappa(opt.reproject_kappa);
    const bool adaptive = opt.reproject_kappa > 0.0;
    if (adaptive) opt.reprojections = 0;
    if ((adaptive || opt.reprojections > 0) && prm.H1.rows != 0)
        throw std::invalid_argument("absla::solve_generic: reprojection needs H_1 = I");
    if (prm.on_start) prm.on_start();

    GenericResult res;
    res.x = x0.empty() ? Vector(n, 0.0) : std::move(x0);
    if (res.x.size() != n) throw std::invalid_argument("absla::solve_generic: size of x0 != cols of A");
    Matrix H = prm.H1.rows ? prm.H1 : Matrix::identity(n);
    if (H.rows != n || H.cols != n) throw std::invalid_argument("absla::solve_generic: H1 must be n x n");

    const std::size_t steps = max_steps ? max_steps : m;
    double largest_x = norm(res.x);              // see equation_holds
    Vector r(m), s, p, v, u(n), z, w, q;
    const Vector none;  // an empty vector used to say "not available yet" in State

    // y = H x   and   y = H^T x   (dense products), with optional reprojection.
    const auto square = [](const Vector& y) { return dot(y, y); };
    auto Hmul = [&](const Vector& x) {
        Vector y(n, 0.0);
        detail::add_product(1.0, H.data.data(), n, n, n, x.data(), y.data());
        for (int t = 0; t < opt.reprojections; ++t) {  // y <- H y : removes rounding errors
            Vector y2(n, 0.0);
            detail::add_product(1.0, H.data.data(), n, n, n, y.data(), y2.data());
            y = std::move(y2);
        }
        if (adaptive) {
            const auto again = [&](const Vector& in) {
                Vector out(n, 0.0);
                detail::add_product(1.0, H.data.data(), n, n, n, in.data(), out.data());
                return out;
            };
            res.reprojected += detail::twice_is_enough(opt.reproject_kappa, dot(x, x), y, again, square, true);
        }
        return y;
    };
    // mu = the squared length of the adaptive rule; a direction that is only rounding noise becomes 0 if `zero`.
    auto HTmul = [&](const Vector& x, const std::function<double(const Vector&)>& mu, bool zero) {
        auto once = [&](const Vector& in) {
            Vector y(n, 0.0);
            std::size_t nonzeros = 0;                  // often x is a unit vector: then only one row of H is needed
            for (double t : in) nonzeros += t != 0.0;
            if (4 * nonzeros > n) {
                detail::add_product_T(1.0, H.data.data(), n, n, n, in.data(), y.data());
                return y;
            }
            for (std::size_t k = 0; k < n; ++k) {
                const double xk = in[k];
                if (xk == 0.0) continue;
                const double* Hk = H.row(k);
                for (std::size_t c = 0; c < n; ++c) y[c] += xk * Hk[c];
            }
            return y;
        };
        Vector y = once(x);
        for (int t = 0; t < opt.reprojections; ++t) y = once(y);
        if (adaptive) res.reprojected += detail::twice_is_enough(opt.reproject_kappa, mu(x), y, once, mu, zero);
        return y;
    };

    // `step` counts equations looked at (0-based), including skipped redundant ones.
    for (std::size_t step = 0; step < m && res.rank < steps; ++step) {
        // residual of the full system at the current point
        for (std::size_t k = 0; k < m; ++k) r[k] = -b[k];
        detail::add_product(1.0, A.data.data(), m, n, n, res.x.data(), r.data());
        s.clear();
        p.clear();

        // ---- choose the scaling vector v, and the search direction p when v needs it -------
        if (prm.v_depends_on_p) {
            // p first (z cannot depend on s here), then v as a function of p.
            z = prm.z(State{step, res.rank, A, b, H, res.x, r, none, none});
            // v(q)^T A q = q^T A q in the conjugate direction subclass, ||A q||^2 in the orthogonally scaled one.
            const auto energy = [&](const Vector& y) {
                const Vector vy = prm.v(State{step, res.rank, A, b, H, res.x, r, none, y});
                return std::fabs(dot(vy, matvec(A, y)));   // fabs: A may be indefinite
            };
            p = HTmul(z, energy, true);
            v = prm.v(State{step, res.rank, A, b, H, res.x, r, none, p});
        } else {
            v = prm.v ? prm.v(State{step, res.rank, A, b, H, res.x, r, none, none}) : unit(m, step);
        }
        if (v.size() != m) throw std::invalid_argument("absla::solve_generic: v must have size m");

        // u = A^T v, then s = H u  (the part of equation "v" not implied by the previous ones)
        u = matTvec(A, v);
        s = Hmul(u);
        const double tau = dot(v, r);            // violation of the scaled equation
        const double nu = norm(u);               // ||A^T v||
        const double ns = norm(s);               // ||H A^T v||

        // ---- zero test: is the equation dependent on the previous ones? --------------------
        // Once n independent equations are used H is the zero matrix, so everything else is
        // dependent by theory; testing rank == n avoids chasing rounding noise.
        if (res.rank == n || ns <= opt.dep_tol * std::max(nu, 1e-300)) {
            if (detail::equation_holds(tau, detail::rhs_size(v, b), nu, norm(res.x), opt.res_tol, largest_x)) {
                res.dependent_steps.push_back(step);  // redundant and compatible: skip it
                continue;
            }
            res.compatible = false;                   // dependent but violated: no solution
            res.failed_step = step;
            res.message = "incompatible system";
            break;
        }

        // ---- search direction ---------------------------------------------------------------
        if (!prm.v_depends_on_p) {
            z = prm.z(State{step, res.rank, A, b, H, res.x, r, s, none});
            p = HTmul(z, square, false);
        }
        const double up = dot(u, p);             // u^T p = v^T A p, must be nonzero
        if (!detail::usable_denominator(up, nu * norm(p))) {
            res.breakdown = true;
            res.failed_step = step;
            res.message = "condition v_i^T A p_i != 0 violated (bad choice of z_i)";
            break;
        }
        const double alpha = tau / up;
        for (std::size_t c = 0; c < n; ++c) res.x[c] -= alpha * p[c];   // x <- x - alpha p
        largest_x = std::max(largest_x, norm(res.x));

        // ---- update the Abaffian:  H <- H - s (H^T w)^T / (w^T s)  --------------------------
        w = prm.w ? prm.w(State{step, res.rank, A, b, H, res.x, r, s, p}) : z;
        q = w == z ? p : HTmul(w, square, false);                            // q = H^T w
        const double ws = dot(w, s);             // w^T s, must be nonzero
        if (!detail::usable_denominator(ws, norm(w) * ns)) {
            res.breakdown = true;
            res.failed_step = step;
            res.message = "condition w_i^T H_i A^T v_i != 0 violated (bad choice of w_i)";
            break;
        }
        Vector f = s;
        for (double& t : f) t /= ws;
        detail::add_outer(-1.0, f.data(), q.data(), H.data.data(), n, n, n);

        res.P.push_back(p);
        res.V.push_back(v);
        res.U.push_back(u);
        ++res.rank;
    }
    res.H = std::move(H);
    return res;
}

// ---------------------------------------------------------------------------------------------
// ABS iterative refinement  (Spedicato et al.; Mirnia 1996 found ONE sweep is usually enough).
//
// After solving, rounding errors leave a small residual  r = A x - b.  Classic iterative
// refinement solves A t = r and subtracts t from x.  In the ABS framework the same search
// directions p_k and scaling vectors v_k that solved the system can be REUSED to solve
// A t = r cheaply (O(m n) instead of a new factorisation):
//        t_1 = 0;   for k = 1..rank:  alpha_k = (u_k^T t_k - v_k^T r) / (u_k^T p_k),
//                                      t_{k+1} = t_k - alpha_k p_k
//        x <- x - t_{m+1}
// `sweeps` repeats the process.  Returns the final residual norm ||A x - b||.
// ---------------------------------------------------------------------------------------------
inline double refine(const Matrix& A, const Vector& b, GenericResult& res, int sweeps = 1) {
    const std::size_t n = A.cols;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        Vector r = matvec(A, res.x);
        for (std::size_t k = 0; k < r.size(); ++k) r[k] -= b[k];   // r = A x - b
        Vector t(n, 0.0);
        for (std::size_t k = 0; k < res.P.size(); ++k) {
            const double alpha = (dot(res.U[k], t) - dot(res.V[k], r)) / dot(res.U[k], res.P[k]);
            for (std::size_t c = 0; c < n; ++c) t[c] -= alpha * res.P[k][c];
        }
        for (std::size_t c = 0; c < n; ++c) res.x[c] -= t[c];
    }
    return residual_norm(A, res.x, b);
}

}  // namespace absla
