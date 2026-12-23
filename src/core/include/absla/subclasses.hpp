// subclasses.hpp - READY-MADE PARAMETER CHOICES: the named algorithms of the ABS class.
//
// Each function in namespace absla::params returns a `Parameters` object (see core.hpp) that,
// handed to absla::solve_generic(), runs one named method.  They are grouped by the SUBCLASS of
// the scaled ABS class they belong to, i.e. by the choice of the scaling vector v_i:
//
//  (1) BASIC CLASS, v_i = e_i  (the equations are used as they are)
//        implicit_lu()        Gaussian elimination in ABS form            z = w = e_i
//        implicit_lu_pivot()  ... with column pivoting (implicit LX)      z = w = e_k, k = argmax|s_k|
//        huang()              Gram-Schmidt on the rows -> min-norm sol.   z = w = a_i
//        weighted_huang(G)    min-norm solution in the norm  x^T G x      H_1 = G^{-1}, z = w = a_i
//
//  (2) CONJUGATE DIRECTION SUBCLASS, v_i = p_i   (for A symmetric positive definite)
//        abs_cholesky()       implicit Cholesky                           z = w = e_i
//        hestenes_stiefel()   conjugate gradients (CG), same iterates     z = w = r_i (residual)
//      x_{i+1} minimises the ENERGY norm of the error over x_1 + span(p_1..p_i); the search
//      directions are A-conjugate (p_i^T A p_j = 0).
//
//  (3) ORTHOGONALLY SCALED SUBCLASS, v_i = A p_i   (A of full column rank; also m > n)
//        implicit_qr()        implicit QR, solves least squares when m > n  z = w = e_i
//        gmres()              GMRES / conjugate residual, same iterates     z = w = r_i
//      x_{i+1} minimises the RESIDUAL norm over x_1 + span(p_1..p_i); the scaling vectors v_i are
//      orthogonal and the search directions are A^T A-conjugate.
//
//  (4) OPTIMALLY STABLE SUBCLASS, v_i = A^{-T} p_i -- handled by a dedicated solver below
//      (solve_optimally_stable), because the inverse must never be formed.
//        os_huang()           Huang as a member of the subclass            t_i = e_i
//        craig()              Craig's method in ABS form                    t_i = r_i
//      The search vectors are ORTHOGONAL and x_{i+1} is the vector of least Euclidean norm that
//      satisfies the first i scaled equations: ||x_i - x*|| decreases monotonically.
//
// For every method, `Options::reprojections = 1` (core.hpp) switches on the "reprojection" trick that
// makes the Huang-type methods much more accurate ("modified Huang").
#pragma once
#include "core.hpp"

namespace absla {
namespace params {

// ---- (1) basic class ------------------------------------------------------------------------

// Implicit LU: z_i = w_i = e_i, using the unit vectors in order (the next one for every executed
// equation).  Equivalent to Gaussian elimination without pivoting: it breaks down (reported in
// GenericResult::breakdown) if a zero pivot appears.
inline Parameters implicit_lu() {
    Parameters P;
    P.uses_residual = false;
    P.name = "implicit LU";
    P.z = [](const State& st) { return unit(st.A.cols, std::min(st.executed, st.A.cols - 1)); };
    return P;
}

// Implicit LU with column pivoting = implicit LX: z_i = w_i = e_k where k is the UNUSED column with
// the largest |s_i(k)|.  Never breaks down on a regular problem.  (A compact, much cheaper version
// of the same algorithm is solve_implicit() in implicit_lx.hpp.)
inline Parameters implicit_lu_pivot() {
    Parameters P;
    P.uses_residual = false;
    P.name = "implicit LX (column pivoting)";
    auto used = std::make_shared<std::vector<char>>();   // which columns were already chosen
    P.on_start = [used]() { used->clear(); };            // forget them when a new solve starts
    P.z = [used](const State& st) {
        if (used->size() != st.A.cols) used->assign(st.A.cols, 0);
        std::size_t k = 0;
        double best = -1.0;
        for (std::size_t j = 0; j < st.A.cols; ++j)
            if (!(*used)[j] && std::fabs(st.s[j]) > best) best = std::fabs(st.s[j]), k = j;
        (*used)[k] = 1;
        return unit(st.A.cols, k);
    };
    return P;
}

// Huang's method: z_i = w_i = a_i (the i-th row of A).  The search directions are the Gram-Schmidt
// orthogonalisation of the rows, H_i is an orthogonal projector and, started from x_1 = 0, x_{i+1}
// is the minimum-norm solution of the first i equations.  Use Options::reprojections = 1 for the
// accurate "modified Huang" variant.
inline Parameters huang() {
    Parameters P;
    P.uses_residual = false;
    P.name = "Huang";
    P.z = [](const State& st) { return Vector(st.A.row(st.i), st.A.row(st.i) + st.A.cols); };
    return P;
}

// Weighted Huang: H_1 = G^{-1} with G symmetric positive definite (give G^{-1} directly).  The
// result is the solution of A x = b with minimum G-weighted norm  x^T G x.
inline Parameters weighted_huang(const Matrix& G_inverse) {
    Parameters P = huang();
    P.name = "weighted Huang";
    P.H1 = G_inverse;
    return P;
}

// ---- (2) conjugate direction subclass (v_i = p_i) -----------------------------------------------

// Implicit Cholesky (A symmetric positive definite): v_i = p_i, z_i = w_i = e_i.
inline Parameters abs_cholesky() {
    Parameters P;
    P.uses_residual = false;
    P.name = "conjugate direction (ABS Cholesky)";
    P.v_depends_on_p = true;
    P.z = [](const State& st) { return unit(st.A.cols, std::min(st.executed, st.A.cols - 1)); };
    P.v = [](const State& st) { return st.p; };
    return P;
}

// Hestenes-Stiefel / conjugate gradients (A symmetric positive definite): v_i = p_i and
// z_i = w_i = r_i, the CURRENT RESIDUAL A x_i - b.  In exact arithmetic the iterates x_i coincide
// with those of the classical conjugate gradient method.
inline Parameters hestenes_stiefel() {
    Parameters P;
    P.name = "conjugate direction (ABS Hestenes-Stiefel / CG)";
    P.v_depends_on_p = true;
    P.z = [](const State& st) { return st.r; };   // the residual (m = n here, so it has size n)
    P.v = [](const State& st) { return st.p; };
    return P;
}

// ---- (3) orthogonally scaled subclass (v_i = A p_i) ---------------------------------------------

// Implicit QR: v_i = A p_i, z_i = w_i = e_i.  For m > n run it for n steps (max_steps = n in
// solve_generic) to obtain the least-squares solution.
inline Parameters implicit_qr() {
    Parameters P;
    P.uses_residual = false;
    P.name = "orthogonally scaled (implicit QR)";
    P.v_depends_on_p = true;
    P.z = [](const State& st) { return unit(st.A.cols, std::min(st.executed, st.A.cols - 1)); };
    P.v = [](const State& st) { return matvec(st.A, st.p); };
    return P;
}

// GMRES (and, for symmetric A, the conjugate residual method): v_i = A p_i, z_i = w_i = r_i.
// x_{i+1} minimises ||A x - b|| over x_1 + Krylov space, as GMRES does.
inline Parameters gmres() {
    Parameters P;
    P.name = "orthogonally scaled (ABS GMRES / CR)";
    P.v_depends_on_p = true;
    P.z = [](const State& st) {
        Vector z(st.A.cols, 0.0);  // z = A^T r would be the normal-equations residual; here z = r
        for (std::size_t k = 0; k < z.size() && k < st.r.size(); ++k) z[k] = st.r[k];
        return z;
    };
    P.v = [](const State& st) { return matvec(st.A, st.p); };
    return P;
}

}  // namespace params

// ---- (4) optimally stable subclass ----------------------------------------------------------------
//
// The scaling vector is v_i = A^{-T} p_i, which looks unusable (A may be singular or rectangular),
// but the inverse DISAPPEARS from the formulas if the parameters are taken in the range of A^T:
//        z_i = A^T t_i ,   w_i = A^T u_i        (t_i, u_i in R^m chosen by the user)
// Then p_i = H_i^T A^T t_i = A^T (T_i t_i) for an m x m matrix T_i with  H_i^T A^T = A^T T_i,
// so  y_i = T_i t_i  is known, p_i = A^T y_i and  v_i = A^{-T} p_i = y_i.  We only have to keep
// the small recursion  T_1 = I,  T_{i+1} = T_i - (T_i u_i)(A s_i)^T / (w_i^T s_i).
struct OptimallyStableParameters {
    ParamFn t;                // t_i in R^m (REQUIRED): z_i = A^T t_i
    ParamFn u;                // u_i in R^m: w_i = A^T u_i.  Empty means u_i = t_i.
    std::string name = "optimally stable (custom)";
};

inline GenericResult solve_optimally_stable(const Matrix& A, const Vector& b,
                                            const OptimallyStableParameters& prm,
                                            Options opt = {}, std::size_t max_steps = 0) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("absla::solve_optimally_stable: size of b != rows of A");
    if (!prm.t) throw std::invalid_argument("absla::solve_optimally_stable: parameter t is required");
    GenericResult res;
    res.x.assign(n, 0.0);
    Matrix H = Matrix::identity(n);
    Matrix T = Matrix::identity(m);                   // the m x m companion of H, see above
    const std::size_t steps = max_steps ? max_steps : m;
    Vector r(m), s, p;
    const Vector none;

    auto AT = [&](const Vector& y) { return matTvec(A, y); };                  // A^T y
    auto Tmul = [&](const Vector& t) {                                         // T t
        Vector out(m);
        for (std::size_t k = 0; k < m; ++k) out[k] = dot(T.row(k), t.data(), m);
        return out;
    };

    for (std::size_t step = 0; step < m && res.rank < steps; ++step) {
        for (std::size_t k = 0; k < m; ++k) r[k] = dot(A.row(k), res.x.data(), n) - b[k];
        const Vector t = prm.t(State{step, res.rank, A, b, H, res.x, r, none, none});
        if (t.size() != m) throw std::invalid_argument("absla::solve_optimally_stable: t must have size m");
        const Vector y = Tmul(t);       // y = T t :  v_i = y  and  p_i = A^T y
        p = AT(y);
        const double np = norm(p);
        const double tau = dot(y, r);   // v^T r
        const double nz = norm(AT(t));
        // New direction p = 0 means z lies in the span of the previous directions: no news.
        if (res.rank == n || np <= opt.dep_tol * std::max(nz, 1e-300)) {
            if (detail::equation_holds(tau, detail::rhs_size(y, b), np, norm(res.x), opt.res_tol)) {
                res.dependent_steps.push_back(step);
                continue;
            }
            res.compatible = false;
            res.failed_step = step;
            res.message = "incompatible system";
            break;
        }
        s = Vector(n);                  // s = H A^T v = H p
        for (std::size_t k = 0; k < n; ++k) s[k] = dot(H.row(k), p.data(), n);
        const double pp = dot(p, p);                // v^T A p = p^T p
        if (!detail::usable_denominator(pp, 0.0)) {
            res.breakdown = true;
            res.failed_step = step;
            res.message = "p_i^T p_i overflows or vanishes: scale the equations";
            break;
        }
        const double alpha = tau / pp;
        for (std::size_t c = 0; c < n; ++c) res.x[c] -= alpha * p[c];

        const Vector uvec = prm.u ? prm.u(State{step, res.rank, A, b, H, res.x, r, s, p}) : t;
        const Vector Tu = Tmul(uvec);
        const Vector q = AT(Tu);                    // q = H^T w = A^T T u
        const double ws = dot(AT(uvec), s);         // w^T s
        if (!detail::usable_denominator(ws, nz * norm(s))) {
            res.breakdown = true;
            res.failed_step = step;
            res.message = "condition w_i^T H_i A^T v_i != 0 violated";
            break;
        }
        for (std::size_t k = 0; k < n; ++k) {       // H <- H - s q^T / (w^T s)
            const double f = s[k] / ws;
            if (f == 0.0) continue;
            double* Hk = H.row(k);
            for (std::size_t c = 0; c < n; ++c) Hk[c] -= f * q[c];
        }
        Vector As(m);                               // T <- T - (T u)(A s)^T / (w^T s)
        for (std::size_t k = 0; k < m; ++k) As[k] = dot(A.row(k), s.data(), n);
        for (std::size_t k = 0; k < m; ++k) {
            const double f = Tu[k] / ws;
            if (f == 0.0) continue;
            double* Tk = T.row(k);
            for (std::size_t c = 0; c < m; ++c) Tk[c] -= f * As[c];
        }
        res.P.push_back(p);
        res.V.push_back(y);
        res.U.push_back(p);                         // U = A^T v = A^T y = p
        ++res.rank;
    }
    res.H = std::move(H);
    return res;
}

namespace params {
// Huang's method as a member of the optimally stable subclass: t_i = e_i  (so z_i = a_i).
inline OptimallyStableParameters os_huang() {
    OptimallyStableParameters P;
    P.name = "optimally stable: Huang (t_i = e_i)";
    P.t = [](const State& st) { return unit(st.A.rows, st.i); };
    return P;
}
// ABS form of Craig's method: t_i = r_i, the current residual (so z_i = A^T r_i).
inline OptimallyStableParameters craig() {
    OptimallyStableParameters P;
    P.name = "optimally stable: Craig (t_i = r_i)";
    P.t = [](const State& st) { return st.r; };
    return P;
}
}  // namespace params

}  // namespace absla
