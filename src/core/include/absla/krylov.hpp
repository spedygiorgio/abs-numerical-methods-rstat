// krylov.hpp - ITERATIVE solvers: the classical Krylov methods (CG, GMRES, LSQR) and their
//              ABS counterparts, written so that they can be compared on equal terms.
//
// =============================================================================================
// WHY THIS FILE
// =============================================================================================
// Several famous iterative methods are members of the ABS class (Abaffy-Spedicato 1989, CEJOR
// 2010; verified numerically in tests/test_subclasses.cpp):
//
//   classical method                 ABS parameters                         subclass
//   -------------------------------  -------------------------------------  ------------------
//   conjugate gradients (CG)         v_i = p_i,     z_i = w_i = r_i          conjugate direction
//   GMRES / conjugate residual       v_i = A p_i,   z_i = w_i = r_i          orthogonally scaled
//   LSQR / CGLS (least squares)      v_i = A p_i,   z_i = w_i = A^T r_i      orthogonally scaled
//
// (r_i = A x_i - b).  In EXACT arithmetic the ABS form and the classical form produce the same
// iterates x_i.  In FLOATING POINT they differ in one important way:
//
//   * classical CG and LSQR use SHORT RECURRENCES (a few vectors, O(n) memory).  Rounding errors
//     make the directions slowly lose their conjugacy/orthogonality, and on ill-conditioned
//     problems this DELAYS convergence (Greenbaum, Strakos; "loss of orthogonality").
//   * the ABS form carries the Abaffian H_i, which annihilates ALL previous directions: it acts
//     as a FULL re-orthogonalisation.  Price: H_i is kept in limited-memory form
//     H = I - sum_j s_j g_j^T  (limited_memory.hpp), i.e. 2 n k numbers after k steps and
//     O(n k) work per step.  Restarting (forgetting H after `restart` steps) caps the memory.
//   * GMRES already stores its whole Krylov basis (Arnoldi), so ABS-GMRES does not add
//     information; it has the same memory order but about twice the work (two products with A
//     per step, A p and A^T A p, and two passes over the stored vectors).
//
// The question answered by examples/benchmark_iterative.cpp: is the extra information worth
// its price?  (Short answer in README.md, "Iterative methods".)
//
// =============================================================================================
// THE OPERATOR "CONCEPT"
// =============================================================================================
// All solvers are templates on the matrix type `Op`.  An Op only needs
//     op.rows, op.cols                       (sizes)
//     matvec(op, x)   -> Vector  = A x
//     matTvec(op, x)  -> Vector  = A^T x     (only for GMRES-ABS, LSQR and ABS-LSQR)
// found by ordinary or argument-dependent lookup.  absla::Matrix (dense, matrix.hpp) and
// absla::SparseMatrix (CSR, sparse.hpp) qualify; so does any user type that applies A implicitly
// (see the "Strakos" operator in examples/benchmark_iterative.cpp).
//
// Every solver starts from x_0 = 0 and returns an IterativeResult with the convergence history,
// the number of products with A or A^T, and the memory used by its work vectors.
// =============================================================================================
#pragma once
#include <chrono>
#include <functional>
#include <string>

#include "limited_memory.hpp"
#include "sparse.hpp"

namespace absla {

struct IterativeOptions {
    // Stopping test (relative):  ||r|| <= tol ||b||  for square systems (CG, GMRES and ABS forms);
    // ||A^T r|| <= tol ||A^T b||  for least-squares solvers (LSQR, ABS-LSQR).
    double tol = 1e-8;
    // Maximum number of iterations (0 = 2 * number of unknowns, generous for ill-conditioned
    // problems: in exact arithmetic n steps are always enough).
    std::size_t max_iter = 0;
    // GMRES(k) / restarted ABS: after `restart` steps the stored basis (or Abaffian) is
    // discarded and the method restarts from the current x (H = I).  0 = never restart.
    std::size_t restart = 0;
    // ABS forms only, TRUNCATED ABS: keep only the `window` most recent corrections of the
    // Abaffian (H = I - sum over the last `window` steps of s_j g_j^T), a sliding window instead
    // of a restart.  0 = keep everything.  Remarkable special case: for the conjugate direction
    // subclass with z = r (ABS-CG) a window of ONE step already gives the classical CG iterates
    // (in exact arithmetic r_{i+1} is orthogonal to s_j for j < i, so the older corrections
    // vanish: the short recurrence of CG appears by itself).  The same holds for ABS-GMRES on a
    // SYMMETRIC matrix (conjugate residual method).  Larger windows add re-orthogonalisation.
    std::size_t window = 0;
    // CG and Craig only: FULL RE-ORTHOGONALISATION of every new residual against all previous ones
    // (modified Gram-Schmidt, n k extra memory, 4 n k extra work per step).  The textbook cure for
    // the loss of orthogonality; included as the FAIR competitor of the full ABS-CG, which gets the
    // same effect through its Abaffian.
    bool reorthogonalize = false;
    // CG and Craig only: the same for the DIRECTIONS p, made A-conjugate (CG) or orthogonal (Craig) to the
    // previous ones.  Can be used together with reorthogonalize.
    bool reorthogonalize_directions = false;
    // LIMITED re-orthogonalisation: how many previous vectors are stored for each of the two options above
    // (0 = all of them), and which ones: the latest, or the FIRST, as in the conjugate-type codes of the
    // Bergamo package Abspack1 (Spedicato-Bodon, report DMSIA 10/2004).
    std::size_t reorth_vectors = 0;
    bool reorth_first = false;
    // ABS forms only: extra applications of H (reprojection, see core.hpp Options).
    int reprojections = 0;
    // The same, but only where needed (core.hpp Options::reproject_kappa): 0 = off, otherwise >= 1.2, and `reprojections`
    // is ignored.  The length used is the one of the subclass (p^T A p, ||A p||^2, or p^T p for ABS-Craig).  Knowing it for z
    // costs nothing: by Pythagoras it is that of p plus those of the parts removed.  A repeated step costs one more
    // application of H and one more product with A.  When even the second projection leaves nothing new, ABS-Craig starts
    // again from its last point, and the others stop.
    double reproject_kappa = 0.0;
    // ABS forms only: the iteration stops (Krylov space exhausted) when ||s|| <= dep_tol ||u||.
    double dep_tol = 1e-14;
    // Optional observer called after every iteration with (iteration, x, r), where r is the
    // current RECURSIVELY UPDATED residual in the solver's own sign convention.  Used by the
    // benchmark to measure loss of orthogonality.  Not called by LSQR (it does not form r).
    std::function<void(std::size_t, const Vector&, const Vector&)> observer;
};

struct IterativeResult {
    std::string method;
    Vector x;
    std::size_t iterations = 0;
    bool converged = false;
    bool indefinite = false;       // CG only: stopped because p^T A p <= 0
    std::vector<double> history;   // stopping measure (relative) at iteration 0,1,2,...
    std::size_t matvecs = 0;       // products with A or A^T
    std::size_t memory_doubles = 0;// peak size of the work vectors (x and b excluded), in doubles
    double seconds = 0.0;          // wall-clock time of the solve
    std::string message;
    std::size_t reprojected = 0;   // ABS forms only: steps repeated because of reproject_kappa
};

namespace detail_krylov {
inline void axpy(double a, const Vector& x, Vector& y) {   // y += a x
    for (std::size_t k = 0; k < y.size(); ++k) y[k] += a * x[k];
}
// The previous vectors kept for re-orthogonalisation.  remove(y) does  y <- y - sum_j u_j (d_j^T y), one
// vector at a time (modified Gram-Schmidt).  For orthogonal vectors d_j = u_j / ||u_j||^2; for A-conjugate
// ones d_j = A u_j / (u_j^T A u_j).
struct PreviousVectors {
    std::size_t limit = 0;                     // 0 = no limit
    bool first = false;                        // when full: keep the first ones, or the latest ones
    std::vector<Vector> U, D;                  // D is empty when d_j = u_j (unit vectors)
    std::size_t oldest = 0;

    PreviousVectors(const IterativeOptions& opt) : limit(opt.reorth_vectors), first(opt.reorth_first) {}
    void remove(Vector& y) const {
        for (std::size_t j = 0; j < U.size(); ++j) axpy(-dot(D.empty() ? U[j] : D[j], y), U[j], y);
    }
    void keep(Vector u) { store(U, std::move(u)); advance(); }
    void keep(Vector u, Vector d) { store(U, std::move(u)); store(D, std::move(d)); advance(); }
    std::size_t memory_doubles() const { return (U.empty() ? 0 : U[0].size() * U.size()) * (D.empty() ? 1 : 2); }

private:
    bool full_ = false;
    void store(std::vector<Vector>& where, Vector v) {
        if (!full_) where.push_back(std::move(v));
        else if (!first) where[oldest] = std::move(v);
    }
    void advance() {
        if (full_) oldest = (oldest + 1) % limit;
        else full_ = limit > 0 && U.size() == limit;
    }
};
// The best point met.  On very ill-conditioned problems the ABS forms may diverge after a good start, up to
// overflow: if they do not converge, the point returned is the one of smallest residual.
struct BestPoint {
    Vector x;
    double measure = 1.0;                      // that of the starting point x = 0
    explicit BestPoint(std::size_t n) : x(n, 0.0) {}
    void see(const Vector& y, double m) {
        if (m < measure) measure = m, x = y;   // false if m is NaN
    }
};
inline Vector scaled(Vector v, double f) {
    for (double& t : v) t *= f;
    return v;
}
// Name of a method with its re-orthogonalisation, for the tables.
inline std::string reorth_name(const std::string& name, const IterativeOptions& opt) {
    if (!opt.reorthogonalize && !opt.reorthogonalize_directions) return name;
    std::string s = name + (opt.reorth_vectors ? " + reorth. " : " + full reorth. ");
    s += opt.reorthogonalize && opt.reorthogonalize_directions ? "r,p" : opt.reorthogonalize ? "r" : "p";
    if (opt.reorth_vectors) s += (opt.reorth_first ? " first " : " last ") + std::to_string(opt.reorth_vectors);
    return s;
}
using clock = std::chrono::steady_clock;
inline double since(clock::time_point t0) {
    return std::chrono::duration<double>(clock::now() - t0).count();
}
}  // namespace detail_krylov

// =============================================================================================
// 1. CONJUGATE GRADIENTS (Hestenes-Stiefel 1952), A symmetric positive definite.
//    Textbook version: 1 product with A per iteration, 4 work vectors.
// =============================================================================================
template <class Op>
IterativeResult cg(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t n = A.cols;
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * n;
    IterativeResult R;
    R.method = reorth_name("CG", opt);
    R.x.assign(n, 0.0);
    Vector r = b, p = b;                       // r = b - A x with x = 0 (classical sign)
    double rr = dot(r, r);
    const double nb = norm(b);
    PreviousVectors residuals(opt), directions(opt);   // only for re-orthogonalisation
    if (opt.reorthogonalize && nb > 0.0) residuals.keep(scaled(r, 1.0 / nb));
    R.history.push_back(1.0);
    R.memory_doubles = 3 * n;                  // r, p, A p
    if (nb == 0.0) { R.converged = true; R.seconds = since(t0); return R; }
    for (std::size_t it = 1; it <= max_iter; ++it) {
        const Vector Ap = matvec(A, p);
        ++R.matvecs;
        const double pAp = dot(p, Ap);
        if (!detail::usable_denominator(rr, 0.0) || !(pAp <= 0.0 || detail::usable_denominator(pAp, 0.0))) {
            R.message = "r^T r or p^T A p overflows or vanishes: scale the problem";
            break;
        }
        if (!(pAp > 0.0)) { R.indefinite = true; R.message = "p^T A p <= 0: matrix not positive definite"; break; }
        const double alpha = rr / pAp;
        axpy(alpha, p, R.x);
        axpy(-alpha, Ap, r);
        if (opt.reorthogonalize) {
            residuals.remove(r);
            const double nr = norm(r);
            if (nr > 0.0) residuals.keep(scaled(r, 1.0 / nr));
        }
        if (opt.reorthogonalize_directions) directions.keep(p, scaled(Ap, 1.0 / pAp));
        const double rr_new = dot(r, r);
        R.iterations = it;
        R.history.push_back(std::sqrt(rr_new) / nb);
        if (opt.observer) opt.observer(it, R.x, r);
        if (std::sqrt(rr_new) <= opt.tol * nb) { R.converged = true; break; }
        const double beta = rr_new / rr;
        for (std::size_t k = 0; k < n; ++k) p[k] = r[k] + beta * p[k];
        if (opt.reorthogonalize_directions) directions.remove(p);
        rr = rr_new;
        R.memory_doubles = 3 * n + residuals.memory_doubles() + directions.memory_doubles();
    }
    R.seconds = since(t0);
    return R;
}

// =============================================================================================
// 2. GMRES(k) (Saad-Schultz 1986): Arnoldi with modified Gram-Schmidt, Givens rotations for the
//    small least-squares problem, restart after k steps (k = opt.restart, 0 = full GMRES).
//    1 product with A per iteration, (k+1) stored basis vectors.  The history records the
//    residual norm given by the Givens recursion (exact in exact arithmetic, the standard choice).
// =============================================================================================
template <class Op>
IterativeResult gmres(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t n = A.cols;
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * n;
    const std::size_t k = opt.restart ? std::min(opt.restart, max_iter) : max_iter;
    IterativeResult R;
    R.method = opt.restart ? "GMRES(" + std::to_string(opt.restart) + ")" : "GMRES";
    R.x.assign(n, 0.0);
    const double nb = norm(b);
    R.history.push_back(1.0);
    if (nb == 0.0) { R.converged = true; R.seconds = since(t0); return R; }

    std::size_t it = 0;
    while (it < max_iter && !R.converged) {
        // ---- (re)start: r = b - A x, first basis vector v_0 = r / ||r|| ----
        Vector r = b;
        if (it > 0) { const Vector Ax = matvec(A, R.x); ++R.matvecs; axpy(-1.0, Ax, r); }
        const double beta = norm(r);
        if (beta <= opt.tol * nb) { R.converged = true; break; }
        std::vector<Vector> V(1, r);
        for (double& t : V[0]) t /= beta;
        std::vector<Vector> Hh;                 // columns of the Hessenberg matrix (j+2 entries)
        Vector cs, sn, g{beta};                 // Givens rotations and rotated right-hand side
        std::size_t j = 0;
        for (; j < k && it < max_iter; ++j) {
            Vector w = matvec(A, V[j]);
            ++R.matvecs;
            ++it;
            Vector h(j + 2, 0.0);
            for (std::size_t i = 0; i <= j; ++i) {       // modified Gram-Schmidt
                h[i] = dot(w, V[i]);
                axpy(-h[i], V[i], w);
            }
            h[j + 1] = norm(w);
            // apply the previous rotations to the new column, then a new one to kill h[j+1]
            for (std::size_t i = 0; i < j; ++i) {
                const double t = cs[i] * h[i] + sn[i] * h[i + 1];
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1];
                h[i] = t;
            }
            const double rho = std::hypot(h[j], h[j + 1]);
            cs.push_back(rho == 0.0 ? 1.0 : h[j] / rho);
            sn.push_back(rho == 0.0 ? 0.0 : h[j + 1] / rho);
            const double hj1 = h[j + 1];
            h[j] = rho;
            h[j + 1] = 0.0;
            g.push_back(-sn[j] * g[j]);
            g[j] = cs[j] * g[j];
            Hh.push_back(std::move(h));
            const double res = std::fabs(g[j + 1]);
            R.history.push_back(res / nb);
            R.memory_doubles = std::max(R.memory_doubles, (V.size() + 1) * n + (j + 2) * (j + 2));
            if (res <= opt.tol * nb || hj1 == 0.0) { R.converged = res <= opt.tol * nb; ++j; break; }
            for (double& t : w) t /= hj1;
            V.push_back(std::move(w));
        }
        // ---- x += V y, with y solving the j x j upper triangular system H y = g ----
        Vector y(j, 0.0);
        for (std::size_t i = j; i-- > 0;) {
            double t = g[i];
            for (std::size_t c = i + 1; c < j; ++c) t -= Hh[c][i] * y[c];
            y[i] = Hh[i][i] != 0.0 ? t / Hh[i][i] : 0.0;   // 0 only if A is singular
        }
        for (std::size_t i = 0; i < j; ++i) axpy(y[i], V[i], R.x);
        if (opt.observer) {                     // only at the end of a cycle: GMRES has no x_j inside
            Vector rr = b; const Vector Ax = matvec(A, R.x); axpy(-1.0, Ax, rr);
            opt.observer(it, R.x, rr);
        }
        R.iterations = it;
    }
    R.seconds = since(t0);
    return R;
}

// =============================================================================================
// 3. LSQR (Paige-Saunders 1982) for  min ||A x - b||  (any shape; consistent square systems too).
//    Golub-Kahan bidiagonalisation, 2 products (A, A^T) per iteration, 4 work vectors.
//    The history records ||A^T r|| / ||A^T b||, obtained from the recursion for free.
// =============================================================================================
template <class Op>
IterativeResult lsqr(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t m = A.rows, n = A.cols;
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * n;
    IterativeResult R;
    R.method = "LSQR";
    R.x.assign(n, 0.0);
    R.memory_doubles = m + 2 * n + n;          // u, v, w (+ a temporary of size n)
    R.history.push_back(1.0);
    Vector u = b;
    double beta = norm(u);
    if (beta == 0.0) { R.converged = true; R.seconds = since(t0); return R; }
    for (double& t : u) t /= beta;
    Vector v = matTvec(A, u);
    ++R.matvecs;
    double alpha = norm(v);
    if (alpha == 0.0) { R.converged = true; R.seconds = since(t0); return R; }   // b orthogonal to range(A)
    for (double& t : v) t /= alpha;
    Vector w = v;
    double phibar = beta, rhobar = alpha;
    const double alpha1 = alpha, beta1 = beta; // ||A^T b|| = alpha1 beta1, a product that may overflow
    for (std::size_t it = 1; it <= max_iter; ++it) {
        // bidiagonalisation:  beta u = A v - alpha u,   alpha v = A^T u - beta v
        Vector Av = matvec(A, v);
        ++R.matvecs;
        for (std::size_t i = 0; i < m; ++i) u[i] = Av[i] - alpha * u[i];
        beta = norm(u);
        if (beta > 0.0) for (double& t : u) t /= beta;
        Vector ATu = matTvec(A, u);
        ++R.matvecs;
        for (std::size_t j = 0; j < n; ++j) v[j] = ATu[j] - beta * v[j];
        alpha = norm(v);
        if (alpha > 0.0) for (double& t : v) t /= alpha;
        // plane rotation eliminating the subdiagonal beta
        const double rho = std::hypot(rhobar, beta);
        const double c = rhobar / rho, s = beta / rho;
        const double theta = s * alpha;
        rhobar = -c * alpha;
        const double phi = c * phibar;
        phibar = s * phibar;
        axpy(phi / rho, w, R.x);
        for (std::size_t j = 0; j < n; ++j) w[j] = v[j] - (theta / rho) * w[j];
        const double reduction = (phibar / beta1) * (alpha / alpha1) * std::fabs(c);   // ||A^T r_k|| / ||A^T b||
        R.iterations = it;
        R.history.push_back(reduction);
        if (reduction <= opt.tol || phibar <= opt.tol * beta1) { R.converged = true; break; }
        if (alpha == 0.0 || beta == 0.0) { R.message = "bidiagonalisation terminated"; R.converged = true; break; }
    }
    R.seconds = since(t0);
    return R;
}

// =============================================================================================
// 4. THE ABS FORMS (one engine, three parameter choices)
// =============================================================================================
enum class AbsKrylov {
    ConjugateDirection,   // v = p,    z = w = r        -> CG iterates (A symmetric positive definite)
    OrthogonallyScaled,   // v = A p,  z = w = r        -> GMRES / conjugate residual iterates (A square)
    NormalEquations       // v = A p,  z = w = A^T r    -> LSQR / CGLS iterates (any shape, least squares)
};

// The ABS step in operator form (see core.hpp for the general recipe; r = A x - b):
//     z = r  or  A^T r          p = H^T z               v = p  or  A p
//     u = A^T v                 s = H u                 alpha = (v^T r) / (u^T p)
//     x <- x - alpha p          r <- r - alpha A p      (A p = u when v = p, A symmetric;
//                                                         A p = v when v = A p)
//     H <- H - s g^T,  g = H^T w / (w^T s) = p / (z^T s)   (because w = z and p = H^T z)
// The Abaffian is the LowRankAbaffian of limited_memory.hpp (2 vectors per step).
// Products with A per step: 1 for ConjugateDirection, 2 for OrthogonallyScaled (A p, A^T A p),
// 3 for NormalEquations (A^T r, A p, A^T A p).
template <class Op>
IterativeResult abs_krylov(const Op& A, const Vector& b, AbsKrylov kind, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t m = A.rows, n = A.cols;
    if (kind != AbsKrylov::NormalEquations && m != n)
        throw std::invalid_argument("absla::abs_krylov: this subclass needs a square matrix (use NormalEquations)");
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * n;
    IterativeResult R;
    const std::string rs = opt.restart ? "(restart " + std::to_string(opt.restart) + ")"
                         : opt.window ? "(window " + std::to_string(opt.window) + ")" : "";
    R.method = kind == AbsKrylov::ConjugateDirection ? "ABS-CG" + rs
             : kind == AbsKrylov::OrthogonallyScaled ? "ABS-GMRES" + rs : "ABS-LSQR" + rs;
    R.x.assign(n, 0.0);
    Vector r(m);
    for (std::size_t i = 0; i < m; ++i) r[i] = -b[i];          // r = A x - b with x = 0
    LowRankAbaffian H(n);
    const bool normal = kind == AbsKrylov::NormalEquations;

    // stopping measure: ||r|| / ||b||, or ||A^T r|| / ||A^T b|| for least squares
    Vector z;
    auto compute_z = [&]() {
        if (normal) { z = matTvec(A, r); ++R.matvecs; } else { z = r; }
    };
    compute_z();
    const double scale = norm(z);              // ||b|| or ||A^T b|| (x = 0)
    R.history.push_back(1.0);
    if (scale == 0.0) { R.converged = true; R.seconds = since(t0); return R; }
    BestPoint best(n);
    detail::check_kappa(opt.reproject_kappa);
    const bool adaptive = opt.reproject_kappa > 0.0;
    if (adaptive) opt.reprojections = 0;
    std::vector<double> weight;               // adaptive rule only, one per correction in H, see below

    for (std::size_t it = 1; it <= max_iter; ++it) {
        // ---- search direction p = H^T z ----
        double removed = 0.0;
        Vector p = adaptive ? H.apply_transpose(z, weight, removed) : H.apply_transpose(z);
        for (int t = 0; t < opt.reprojections; ++t) p = H.apply_transpose(p);
        // ---- adaptive reprojection ----
        // The length of the subclass is mu(q) = q^T A q (ABS-CG) or ||A q||^2, and in it z is the sum of orthogonal parts:
        //     z = p + sum_j c_j g_j ,  c_j = s_j^T z ,  g_j = p_j / (z_j^T s_j) ,  mu(p_j) = z_j^T s_j
        // so mu(z) = mu(p) + sum_j c_j^2 / (z_j^T s_j), without a product with A.
        Vector Ap = matvec(A, p);
        ++R.matvecs;
        if (adaptive) {
            const auto mu = [&] { return std::fabs(kind == AbsKrylov::ConjugateDirection ? dot(p, Ap) : dot(Ap, Ap)); };
            const double first = mu();         // with fabs: ABS-CG is also used with indefinite matrices
            if (first <= std::fabs(first + removed) / opt.reproject_kappa) {
                p = H.apply_transpose(p);
                Ap = matvec(A, p);
                ++R.matvecs, ++R.reprojected;
                if (mu() < first / opt.reproject_kappa) {
                    R.message = "Krylov space exhausted (the new direction depends on the previous ones)";
                    break;
                }
            }
        }
        // ---- scaling vector v and u = A^T v; Ap = A p ----
        Vector v, u;
        if (kind == AbsKrylov::ConjugateDirection) {
            u = Ap;                            // A symmetric: A^T p = A p, so u = Ap and v = p
        } else {
            u = matTvec(A, Ap);                // v = A p,  u = A^T A p
            ++R.matvecs;
        }
        const Vector& vref = (kind == AbsKrylov::ConjugateDirection) ? p : Ap;
        // ---- s = H u: the part of the new scaled equation not implied by the previous ones ----
        Vector s = H.apply(u);
        for (int t = 0; t < opt.reprojections; ++t) s = H.apply(s);
        const double ns = norm(s), nu = norm(u);
        if (ns <= opt.dep_tol * nu || nu == 0.0) {
            R.message = "Krylov space exhausted (s = H A^T v = 0)";
            break;
        }
        // ---- step:  x <- x - alpha p,  alpha = v^T r / u^T p ----
        const double up = dot(u, p);
        if (up == 0.0) { R.message = "breakdown: v^T A p = 0"; break; }
        const double alpha = dot(vref, r) / up;
        axpy(-alpha, p, R.x);
        axpy(-alpha, Ap, r);                   // r_{i+1} = A x_{i+1} - b, updated recursively
        // ---- Abaffian update with w = z:  g = H^T z / (z^T s) = p / (z^T s) ----
        const double ws = dot(z, s);
        if (ws == 0.0) { R.message = "breakdown: w^T s = 0"; break; }
        for (double& t : p) t /= ws;
        H.S.push_back(std::move(s));
        H.G.push_back(std::move(p));
        if (adaptive) weight.push_back(1.0 / ws);
        if (opt.window && H.S.size() > opt.window) {             // truncated ABS: forget the oldest
            if (adaptive) weight.erase(weight.begin());
            H.S.erase(H.S.begin());
            H.G.erase(H.G.begin());
        }
        // work vectors: 2 per stored step + z, Ap, u, r (and s, p before they are stored)
        R.memory_doubles = std::max(R.memory_doubles, H.memory_doubles() + 3 * n + m);
        // ---- convergence test on the new residual ----
        compute_z();
        R.iterations = it;
        R.history.push_back(norm(z) / scale);
        best.see(R.x, R.history.back());
        if (opt.observer) opt.observer(it, R.x, r);
        if (norm(z) <= opt.tol * scale) { R.converged = true; break; }
        if (!std::isfinite(R.history.back())) { R.message = "overflow: the problem is too ill conditioned"; break; }
        if (opt.restart && H.S.size() == opt.restart) { H.S.clear(); H.G.clear(); weight.clear(); }  // restart: H = I
    }
    if (!R.converged) R.x = std::move(best.x);
    R.seconds = since(t0);
    return R;
}

// Convenience names.
template <class Op> IterativeResult abs_cg(const Op& A, const Vector& b, IterativeOptions o = {}) {
    return abs_krylov(A, b, AbsKrylov::ConjugateDirection, o);
}
template <class Op> IterativeResult abs_gmres(const Op& A, const Vector& b, IterativeOptions o = {}) {
    return abs_krylov(A, b, AbsKrylov::OrthogonallyScaled, o);
}
template <class Op> IterativeResult abs_lsqr(const Op& A, const Vector& b, IterativeOptions o = {}) {
    return abs_krylov(A, b, AbsKrylov::NormalEquations, o);
}

// =============================================================================================
// 5. CRAIG's method (CGNE): minimum-norm solution of a CONSISTENT system A x = b (any shape),
//    i.e. CG applied to A A^T y = b with x = A^T y, without forming A A^T.
//    Textbook version: 2 products per iteration (A p and A^T r), 3 work vectors.
//    opt.reorthogonalize, opt.reorthogonalize_directions: re-orthogonalisation of the residuals and of the
//    directions, full (the fair competitor of ABS-Craig) or limited to opt.reorth_vectors vectors.
// =============================================================================================
template <class Op>
IterativeResult craig(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t m = A.rows, n = A.cols;
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * std::max(m, n);
    IterativeResult R;
    R.method = reorth_name("Craig", opt);
    R.x.assign(n, 0.0);
    Vector r = b;                                  // r = b - A x  (x = 0)
    Vector p = matTvec(A, r);
    ++R.matvecs;
    const double scale = norm(b);
    R.history.push_back(1.0);
    if (scale == 0.0) { R.converged = true; R.seconds = since(t0); return R; }
    double rr = dot(r, r);
    R.memory_doubles = 2 * n + m;
    PreviousVectors residuals(opt), directions(opt);   // only for re-orthogonalisation
    if (opt.reorthogonalize) residuals.keep(scaled(r, 1.0 / std::sqrt(rr)));
    for (std::size_t it = 1; it <= max_iter; ++it) {
        const double pp = dot(p, p);
        if (pp == 0.0) { R.message = "breakdown: A^T r = 0 (inconsistent system?)"; break; }
        const double alpha = rr / pp;
        axpy(alpha, p, R.x);
        const Vector Ap = matvec(A, p);
        axpy(-alpha, Ap, r);
        // In exact arithmetic the residuals of Craig are mutually orthogonal, and so are the directions.
        if (opt.reorthogonalize) residuals.remove(r);
        if (opt.reorthogonalize_directions) directions.keep(scaled(p, 1.0 / std::sqrt(pp)));
        const double rr2 = dot(r, r);
        const Vector ATr = matTvec(A, r);
        R.matvecs += 2;
        for (std::size_t k = 0; k < n; ++k) p[k] = ATr[k] + (rr2 / rr) * p[k];
        if (opt.reorthogonalize_directions) directions.remove(p);
        rr = rr2;
        if (opt.reorthogonalize && rr > 0) residuals.keep(scaled(r, 1.0 / std::sqrt(rr)));
        R.memory_doubles = 2 * n + m + residuals.memory_doubles() + directions.memory_doubles();
        R.iterations = it;
        R.history.push_back(std::sqrt(rr) / scale);
        if (opt.observer) opt.observer(it, R.x, r);
        if (std::sqrt(rr) <= opt.tol * scale) { R.converged = true; break; }
    }
    R.seconds = since(t0);
    return R;
}

// =============================================================================================
// 6. ABS-CRAIG: Craig's method as a member of the OPTIMALLY STABLE subclass (v_i = A^-T p_i,
//    z_i = A^T t_i with t_i = r_i), in limited-memory form.
//
//    The dense version is solve_optimally_stable + params::craig() (subclasses.hpp).  It keeps two
//    matrices: the Abaffian H (n x n) and its m x m companion T with H^T A^T = A^T T.  Both are
//    "identity minus rank-one corrections", so both are stored as lists of vectors:
//        H = I - sum_j s_j g_j^T            g_j = p_j / (w_j^T s_j)
//        T = I - sum_j a_j c_j^T            a_j = y_j / (w_j^T s_j),   c_j = A s_j
//    One step (t = residual, u = t so that T u = y and H^T w = A^T T u = p):
//        y = T t,  p = A^T y,  s = H p,  alpha = y^T r / p^T p,  x <- x - alpha p,
//        w^T s = t^T (A s),  then store the four vectors.
//    Products with A per step: 3 (A^T y, A p for the residual update, A s for T).
//    By Broyden's 1985 theorem (V^T A A^T V diagonal) the error propagation of this subclass
//    is optimal; the comparison with the textbook Craig shows what that is worth in practice.
// =============================================================================================
template <class Op>
IterativeResult abs_craig(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const auto t0 = clock::now();
    const std::size_t m = A.rows, n = A.cols;
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : 2 * std::max(m, n);
    IterativeResult R;
    R.method = opt.restart ? "ABS-Craig(restart " + std::to_string(opt.restart) + ")" : "ABS-Craig";
    R.x.assign(n, 0.0);
    Vector r(m);
    for (std::size_t i = 0; i < m; ++i) r[i] = -b[i];          // ABS convention r = A x - b
    LowRankAbaffian H(n);
    std::vector<Vector> Ta, Tc;                                // T = I - sum a_j c_j^T
    detail::check_kappa(opt.reproject_kappa);
    const bool adaptive = opt.reproject_kappa > 0.0;
    if (adaptive) opt.reprojections = 0;
    std::vector<double> weight;                                // as in abs_krylov
    double last_restart = 2.0 * norm(b);                       // residual when the vectors were last discarded
    BestPoint best(n);
    const double scale = norm(b);
    R.history.push_back(1.0);
    if (scale == 0.0) { R.converged = true; R.seconds = since(t0); return R; }
    for (std::size_t it = 1; it <= max_iter; ++it) {
        const Vector t = r;                                    // t_i = r_i (copy: r changes below)
        double removed = 0.0;                                  // sum of the squared lengths of the parts removed
        const auto T = [&](const Vector& in) {                 // T in (plain sum: exact form)
            Vector out = in;
            for (std::size_t j = 0; j < Ta.size(); ++j) {
                const double c = dot(Tc[j], in);
                if (adaptive) removed += c * c * weight[j];
                for (std::size_t k = 0; k < m; ++k) out[k] -= c * Ta[j][k];
            }
            return out;
        };
        Vector y = T(t);                                       // y = T t
        for (int q = 0; q < opt.reprojections; ++q) y = T(y);
        Vector p = matTvec(A, y);
        if (adaptive) {                                        // the directions are orthogonal: mu(p) = p^T p
            const double first = dot(p, p);
            if (first <= (first + removed) / opt.reproject_kappa) {
                y = T(y);
                p = matTvec(A, y);
                ++R.matvecs, ++R.reprojected;
                if (dot(p, p) < first / opt.reproject_kappa) {
                    // No new direction is left, but rounding errors may have kept the residual above the tolerance.  Start again
                    // from x with its true residual, as in iterative refinement, as long as this makes the residual smaller.
                    r = matvec(A, R.x);
                    ++R.matvecs;
                    for (std::size_t i = 0; i < m; ++i) r[i] -= b[i];
                    best.see(R.x, norm(r) / scale);
                    if (norm(r) <= opt.tol * scale) { R.converged = true; break; }
                    if (norm(r) <= 0.5 * last_restart) {
                        last_restart = norm(r);
                        H.S.clear(), H.G.clear(), Ta.clear(), Tc.clear(), weight.clear();
                        --it;                                  // no step was made
                        continue;
                    }
                    R.message = "Krylov space exhausted (the new direction depends on the previous ones)";
                    break;
                }
            }
        }
        Vector s = H.apply(p);
        for (int q = 0; q < opt.reprojections; ++q) s = H.apply(s);
        const double np = norm(p), ns = norm(s);
        if (np == 0.0 || ns <= opt.dep_tol * np) { R.message = "Krylov space exhausted (H p = 0)"; break; }
        const double alpha = dot(y, r) / dot(p, p);            // v^T A p = y^T A A^T y = p^T p
        axpy(-alpha, p, R.x);
        const Vector Ap = matvec(A, p);
        axpy(-alpha, Ap, r);
        const Vector As = matvec(A, s);
        R.matvecs += 3;
        const double ws = dot(t, As);                          // w^T s = (A^T t)^T s = t^T A s
        if (ws == 0.0) { R.message = "breakdown: w^T s = 0"; break; }
        for (double& v : p) v /= ws;
        for (double& v : y) v /= ws;
        H.S.push_back(std::move(s));
        H.G.push_back(std::move(p));
        Ta.push_back(std::move(y));
        Tc.push_back(As);
        if (adaptive) weight.push_back(1.0 / ws);
        R.memory_doubles = std::max(R.memory_doubles, H.memory_doubles() + 2 * m * Ta.size() + n + 3 * m);
        R.iterations = it;
        R.history.push_back(norm(r) / scale);
        best.see(R.x, R.history.back());
        if (opt.observer) opt.observer(it, R.x, r);
        if (norm(r) <= opt.tol * scale) { R.converged = true; break; }
        if (!std::isfinite(R.history.back())) { R.message = "overflow: the problem is too ill conditioned"; break; }
        if (opt.restart && H.S.size() == opt.restart) { H.S.clear(); H.G.clear(); Ta.clear(); Tc.clear(); weight.clear(); }
    }
    if (!R.converged) R.x = std::move(best.x);
    R.seconds = since(t0);
    return R;
}

}  // namespace absla
