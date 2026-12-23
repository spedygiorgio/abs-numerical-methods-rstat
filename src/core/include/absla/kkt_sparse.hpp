// kkt_sparse.hpp - LARGE SPARSE equality-constrained quadratic programs with FEW constraints,
// solved with the ABS projector in limited-memory form + projected conjugate gradients.
//
// THE PROBLEM (same as kkt.hpp)
//      minimise  1/2 p^T G p - g^T p     subject to   C p = c
//   G n x n sparse symmetric, positive definite on Null(C);  C k x n sparse, k << n.
//   KKT conditions:   G p + C^T lambda = g ,   C p = c.
//
// WHY ABS
//   The dense null-space method of kkt.hpp forms a basis Z of Null(C) (n x (n-k) numbers) and the
//   reduced matrix Z^T G Z: impossible for n = 10^5.  But the Huang Abaffian of the constraints,
//        H = I - Q Q^T      (Q: n x k, orthonormal, ONE vector per constraint, see StreamingHuang)
//   is the orthogonal PROJECTOR onto Null(C).  It is all that the conjugate gradient method needs
//   to work inside the feasible set ("projected CG", Gould-Hribar-Nocedal 2001):
//     1. Huang on C p = c (one pass over the k sparse rows): p0 = minimum-norm feasible point and Q.
//     2. CG on the reduced problem, never forming Z: every residual is projected with H,
//            r = G p - g ,  z = H r ,  d = -z + beta d , ...   (all iterates stay feasible).
//     3. Multipliers from C^T lambda = g - G p:  the right-hand side lies in range(C^T), so
//        lambda solves the k x k normal equations (C C^T) lambda = C (g - G p).
//   Memory: the k Huang vectors (n k numbers) + a few vectors of length n; G and C stay sparse.
//
//   The iterates stay feasible to rounding level even after hundreds of CG steps.
//
// PRECONDITIONING = ANOTHER CHOICE OF H_1
//   Without it the iterations grow like the square root of the condition number of G.  With H_1 = M^{-1}, M = L L^T close to G
//   (incomplete_cholesky.hpp), the Abaffian after the k constraints is
//        H = M^{-1} - M^{-1} C^T (C M^{-1} C^T)^{-1} C M^{-1} ,
//   which is the "constraint preconditioner" of the literature on saddle-point systems.  It needs no code of its own: it is
//   the method above in the unknown u, p = L^{-T} u, with L^{-1} G L^{-T}, C L^{-T} and L^{-1} g in place of G, C and g.
#pragma once
#include <limits>

#include "incomplete_cholesky.hpp"
#include "kkt.hpp"
#include "limited_memory.hpp"
#include "sparse.hpp"

namespace absla {

struct ProjectedCgOptions {
    double tol = 1e-10;           // stop when ||H (G p - g)|| <= tol * max(||H g||, ||H G p0||), p0 the starting point
    std::size_t max_iter = 0;     // 0 = n (CG terminates in at most n - k steps in exact arithmetic)
    double dep_tol = 1e-10;       // redundant-constraint test of the Huang step (auto_tol allowed)
    bool precondition = true;     // H_1 = M^{-1}, M = L L^T the incomplete Cholesky factorization of G; if it fails, H_1 = I
    IncompleteCholeskyOptions cholesky{};
};
using ProjectedCGOptions [[deprecated("renamed ProjectedCgOptions")]] = ProjectedCgOptions;   // name until 2.0.0

struct SparseKktResult {
    Vector p, lambda;
    std::size_t rank = 0;          // independent constraints found
    std::size_t iterations = 0;    // projected CG iterations
    bool compatible = true;
    bool converged = false;
    bool indefinite = false;       // stopped because d^T G d <= 0 for a direction d of Null(C)
    double kkt_residual = 0;       // max-norm of [G p + C^T lambda - g ; C p - c]
    double memory_doubles = 0;     // extra storage beyond G, C (Huang vectors, work vectors, preconditioner; an index
                                   // counts as a number)
    bool preconditioned = false;   // false also when the incomplete factorization failed
    std::string message;
};

inline SparseKktResult solve_kkt_projected_cg(const SparseMatrix& G, const Vector& g,
                                              const SparseMatrix& C, const Vector& c,
                                              ProjectedCgOptions opt = {}) {
    const std::size_t n = G.rows, k = C.rows;
    SparseKktResult res;
    res.lambda.assign(k, 0.0);

    // ---- preconditioner: from here on the unknown is u, p = L^{-T} u (L = I without preconditioner) ----
    IncompleteCholesky F;
    if (opt.precondition) F = incomplete_cholesky(G, opt.cholesky);
    res.preconditioned = F.ok;
    auto to_u_space = [&](Vector v) { if (F.ok) F.solve_L(v.data()); return v; };        // gradients: L^{-1} v
    auto to_p = [&](Vector u) { if (F.ok) F.solve_LT(u.data()); return u; };             // points:    L^{-T} u
    auto product = [&](const Vector& u) { return to_u_space(matvec(G, to_p(u))); };

    // ---- step 1: Huang (limited memory) on the constraints ----
    StreamingHuang huang(n, opt.dep_tol);
    Vector row(n, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) row[C.col[q]] = C.val[q];
        if (F.ok) F.solve_L(row.data());
        const auto st = huang.add_equation(row.data(), c[i]);
        std::fill(row.begin(), row.end(), 0.0);
        if (st == StreamingHuang::Status::Incompatible) {
            res.compatible = false;
            res.message = "the constraints C p = c are incompatible";
            return res;
        }
    }
    res.rank = huang.rank();
    const Matrix& Q = huang.row_space_basis();
    auto project = [&](Vector v, int passes = 2) {   // v <- H v = v - Q Q^T v
        for (int pass = 0; pass < passes; ++pass) {
            Vector t(Q.rows, 0.0);
            detail::add_product(1.0, Q.data.data(), Q.rows, n, n, v.data(), t.data());
            detail::add_product_T(-1.0, Q.data.data(), Q.rows, n, n, t.data(), v.data());
        }
        return v;
    };

    // ---- step 2: projected conjugate gradients, starting from the feasible p0 ----
    Vector u = huang.x(), p = to_p(u);
    Vector r = matvec(G, p);
    // The projected residual H (G p - g) is judged against the two terms it is the difference of, H g and H G p0.
    // H g alone is not enough: it is zero, or only rounding noise, when g is zero or a combination of the rows of C.
    // If both are noise, p0 is already the solution: the last term is the rounding error of G p0 - g.
    auto sizes = [&](const Vector& at) {                            // |G| |p| + |g|
        Vector s(n);
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = std::fabs(g[i]);
            for (std::size_t q = G.row_ptr[i]; q < G.row_ptr[i + 1]; ++q) s[i] += std::fabs(G.val[q] * at[G.col[q]]);
        }
        return s;
    };

    // The multipliers that fit v best, min ||v - C^T lambda||, from (C C^T) lambda = C v (k x k, dense, small), and what
    // remains of v: its projection on Null(C).  Unlike Q this is in the original unknowns.  The second pass corrects the
    // rounding errors of the normal equations.
    Matrix M(k, k, 0.0);
    {
        Vector dense(n, 0.0);
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) dense[C.col[q]] = C.val[q];
            for (std::size_t l = 0; l <= i; ++l) M(i, l) = M(l, i) = C.row_dot(l, dense.data());
            for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) dense[C.col[q]] = 0;
        }
    }
    auto split = [&](Vector& v, Vector& lambda) {
        lambda.assign(k, 0.0);
        for (int pass = 0; pass < 2 && k > 0; ++pass) {
            const Vector step = solve_implicit(M, matvec(C, v)).x;   // redundant constraints get a zero multiplier
            const Vector part = matTvec(C, step);
            for (std::size_t i = 0; i < k; ++i) lambda[i] += step[i];
            for (std::size_t j = 0; j < n; ++j) v[j] -= part[j];
        }
        return norm(v);
    };
    auto unexplained = [&](Vector v) { return split(v, res.lambda); };

    const std::size_t max_iter = opt.max_iter ? opt.max_iter : n;
    const double wanted = opt.tol * std::max(unexplained(g), unexplained(r));
    const Vector gu = to_u_space(g);
    r = to_u_space(std::move(r));
    double stop = std::max(opt.tol * std::max(norm(project(gu)), norm(project(r))), 1e-15 * norm(to_u_space(sizes(p))));
    for (std::size_t j = 0; j < n; ++j) r[j] -= gu[j];              // r = L^{-1} (G p - g)
    double before = std::numeric_limits<double>::infinity();
    for (;;) {
        Vector z = project(r);
        Vector d(n);
        for (std::size_t j = 0; j < n; ++j) d[j] = -z[j];
        double rz = dot(z, z);
        while (std::sqrt(rz) > stop && res.iterations < max_iter) {
            const Vector Gd = product(d);
            const double dGd = dot(d, Gd);
            if (dGd <= 0) { res.indefinite = true; res.message = "G is not positive definite on Null(C)"; break; }
            const double alpha = rz / dGd;
            // The part of r outside Null(C) would grow until it hides the rest (it tends to C^T lambda).  It plays no role, since
            // H r = H (H r): r is replaced by z at each step (Gould, Hribar and Nocedal 2001), and one projection is enough.
            for (std::size_t j = 0; j < n; ++j) { u[j] += alpha * d[j]; z[j] += alpha * Gd[j]; }
            z = project(std::move(z), 1);
            const double rz_new = dot(z, z);
            const double beta = rz_new / rz;
            rz = rz_new;
            for (std::size_t j = 0; j < n; ++j) d[j] = -z[j] + beta * d[j];
            ++res.iterations;
        }
        // ---- step 3: the multipliers, and the true residual ----
        // The norm used above is that of the unknown u, and its residual was updated by recursion.  The answer is judged on
        // G p - g computed again, in the original unknown.  If it is not small enough the iteration goes on from there.
        res.p = to_p(u);
        r = matvec(G, res.p);
        Vector y(n);
        for (std::size_t j = 0; j < n; ++j) { r[j] -= g[j]; y[j] = -r[j]; }
        const double left = split(y, res.lambda);
        // The factor 2 forgives the last digits of the recursion; the second term is the rounding error of the residual.
        res.converged = left <= std::max(2 * wanted, 1e-15 * norm(sizes(res.p))) && !res.indefinite;
        if (res.converged || res.indefinite || res.iterations >= max_iter || !(left < 0.5 * before)) break;
        before = left;
        stop = std::min(stop, std::sqrt(rz)) * std::max(1e-3, 0.1 * wanted / left);
        r = to_u_space(std::move(r));
    }
    p = res.p;

    // ---- a posteriori check ----
    Vector r1 = matvec(G, p), r2 = matvec(C, p), Ctl = matTvec(C, res.lambda);
    double w = 0;
    for (std::size_t j = 0; j < n; ++j) w = std::max(w, std::fabs(r1[j] + Ctl[j] - g[j]));
    for (std::size_t i = 0; i < k; ++i) w = std::max(w, std::fabs(r2[i] - c[i]));
    res.kkt_residual = w;
    res.memory_doubles = static_cast<double>(huang.memory_doubles()) + 6.0 * n + 2.0 * F.nnz();
    return res;
}

}  // namespace absla
