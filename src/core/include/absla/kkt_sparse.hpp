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
//   The projection is applied twice per use ("twice is enough", Broyden 1985 / reprojection), so
//   the iterates stay feasible to rounding level even after hundreds of CG steps.
#pragma once
#include "kkt.hpp"
#include "limited_memory.hpp"
#include "sparse.hpp"

namespace absla {

struct ProjectedCgOptions {
    double tol = 1e-10;           // stop when ||H (G p - g)|| <= tol * max(||H g||, ||H G p0||), p0 the starting point
    std::size_t max_iter = 0;     // 0 = n (CG terminates in at most n - k steps in exact arithmetic)
    double dep_tol = 1e-10;       // redundant-constraint test of the Huang step (auto_tol allowed)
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
    double memory_doubles = 0;     // extra storage beyond G, C (Huang vectors + work vectors)
    std::string message;
};

inline SparseKktResult solve_kkt_projected_cg(const SparseMatrix& G, const Vector& g,
                                              const SparseMatrix& C, const Vector& c,
                                              ProjectedCgOptions opt = {}) {
    const std::size_t n = G.rows, k = C.rows;
    SparseKktResult res;
    res.lambda.assign(k, 0.0);

    // ---- step 1: Huang (limited memory) on the constraints ----
    StreamingHuang huang(n, opt.dep_tol);
    Vector row(n, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) row[C.col[q]] = C.val[q];
        const auto st = huang.add_equation(row.data(), c[i]);
        for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) row[C.col[q]] = 0.0;
        if (st == StreamingHuang::Status::Incompatible) {
            res.compatible = false;
            res.message = "the constraints C p = c are incompatible";
            return res;
        }
    }
    res.rank = huang.rank();
    const std::vector<Vector>& Q = huang.row_space_basis();
    auto project = [&](Vector v) {           // v <- H v = v - Q Q^T v, twice
        for (int pass = 0; pass < 2; ++pass)
            for (const Vector& qv : Q) {
                const double t = dot(qv, v);
                for (std::size_t j = 0; j < n; ++j) v[j] -= t * qv[j];
            }
        return v;
    };

    // ---- step 2: projected conjugate gradients, starting from the feasible p0 ----
    Vector p = huang.x();
    Vector r = matvec(G, p);
    // The projected residual H (G p - g) is judged against the two terms it is the difference of, H g and H G p0.
    // H g alone is not enough: it is zero, or only rounding noise, when g is zero or a combination of the rows of C.
    // If both are noise, p0 is already the solution: the last term is the rounding error of G p0 - g.
    const double terms = std::max(norm(project(g)), norm(project(r)));
    Vector size(n, 0.0);                                            // |G| |p0| + |g|
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t q = G.row_ptr[i]; q < G.row_ptr[i + 1]; ++q) size[i] += std::fabs(G.val[q] * p[G.col[q]]);
        size[i] += std::fabs(g[i]);
    }
    const double stop = std::max(opt.tol * terms, 1e-15 * norm(size));
    for (std::size_t j = 0; j < n; ++j) r[j] -= g[j];               // r = G p - g
    Vector z = project(r);
    Vector d(n);
    for (std::size_t j = 0; j < n; ++j) d[j] = -z[j];
    double rz = dot(r, z);
    const std::size_t max_iter = opt.max_iter ? opt.max_iter : n;
    while (res.iterations < max_iter) {
        if (norm(z) <= stop) { res.converged = true; break; }
        const Vector Gd = matvec(G, d);
        const double dGd = dot(d, Gd);
        if (dGd <= 0) { res.indefinite = true; res.message = "G is not positive definite on Null(C)"; break; }
        const double alpha = rz / dGd;
        for (std::size_t j = 0; j < n; ++j) { p[j] += alpha * d[j]; r[j] += alpha * Gd[j]; }
        z = project(r);
        const double rz_new = dot(r, z);
        const double beta = rz_new / rz;
        rz = rz_new;
        for (std::size_t j = 0; j < n; ++j) d[j] = -z[j] + beta * d[j];
        ++res.iterations;
    }
    if (!res.converged && norm(z) <= stop) res.converged = true;
    res.p = p;

    // ---- step 3: multipliers from (C C^T) lambda = C (g - G p)  (k x k, dense, small) ----
    Vector y = matvec(G, p);
    for (std::size_t j = 0; j < n; ++j) y[j] = g[j] - y[j];
    Matrix M(k, k, 0.0);
    Vector rhs = matvec(C, y);
    std::vector<Vector> Cd(k, Vector(n, 0.0));     // dense copies of the rows (k n numbers, like Q)
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t q = C.row_ptr[i]; q < C.row_ptr[i + 1]; ++q) Cd[i][C.col[q]] = C.val[q];
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t l = 0; l <= i; ++l) M(i, l) = M(l, i) = C.row_dot(l, Cd[i].data());
    ImplicitResult lam = solve_implicit(M, rhs);   // redundant constraints get a zero multiplier
    res.lambda = lam.x;

    // ---- a posteriori check ----
    Vector r1 = matvec(G, p), r2 = matvec(C, p), Ctl = matTvec(C, res.lambda);
    double w = 0;
    for (std::size_t j = 0; j < n; ++j) w = std::max(w, std::fabs(r1[j] + Ctl[j] - g[j]));
    for (std::size_t i = 0; i < k; ++i) w = std::max(w, std::fabs(r2[i] - c[i]));
    res.kkt_residual = w;
    res.memory_doubles = static_cast<double>(huang.memory_doubles()) + 6.0 * n;
    return res;
}

}  // namespace absla
