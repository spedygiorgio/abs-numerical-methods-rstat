// implicit_qr.hpp - COMPACT implicit QR algorithm of the ABS class, with the two kinds of
// REPROJECTION recommended by Spedicato and Bodon for linear least squares.
//
// =============================================================================================
// WHAT THE ALGORITHM IS
// =============================================================================================
// The implicit QR algorithm is the member of the ORTHOGONALLY SCALED subclass of the scaled ABS
// class obtained with
//        H_1 = I,    z_i = w_i = e_i,    v_i = A p_i          (v_i: "scaling vector")
// (Spedicato-Xia, NATO ASI 434 (1994) ch. 11 sec. 4.5; arXiv math/0105075, Algorithm 3).
// The scaled ABS class imposes, at step i, the scaled equation  v_i^T (A x - b) = 0.  Because
// v_i = A p_i, after n steps the iterate satisfies
//        V^T (A x - b) = P^T A^T (A x - b) = 0,      P = (p_1 .. p_n) nonsingular,
// i.e. the NORMAL EQUATIONS  A^T A x = A^T b:  for m >= n the algorithm returns the LEAST SQUARES
// solution in n steps, without forming A^T A.  The scaling vectors v_i are mutually orthogonal and
// the search vectors p_i are A^T A-conjugate.  The matrix P is upper triangular with unit diagonal,
// and A P = V, so  A = V P^{-1}  is a QR factorisation of A with unnormalised Q = V and R = P^{-1}
// (hence the name).  In this light the algorithm is a Gram-Schmidt orthogonalisation of the
// COLUMNS of A in which the coefficients are accumulated in P instead of R.
//
// =============================================================================================
// THE COMPACT FORM USED HERE
// =============================================================================================
// With z_i = w_i = e_i the Abaffian update is
//        H_{i+1}^T = (I - p_i u_i^T / delta_i) H_i^T,     u_i = A^T v_i,  delta_i = u_i^T p_i,
// and only the COLUMNS h_k = H_i^T e_k, k >= i, are ever needed (p_i = h_i).  Column h_k has
// nonzeros only in positions <= k, so the "Abaffian" is stored as an upper triangle (n^2/2
// numbers), exactly as the implicit LU algorithm does (math/0105075: "the matrices H_i and P_i
// have the same structure as that in the implicit LU algorithm").  One step costs
//        y_i = A p_i  (m i),   u_i = A^T v_i  (m n),   h_k -= (u_i^T h_k / delta_i) p_i  (i (n-i))
// so the whole run costs about  1.5 m n^2 + n^3/6  multiplications.
//
// =============================================================================================
// REPROJECTION (the point of this file)
// =============================================================================================
// In floating point the computed v_i slowly lose their mutual orthogonality, and the computed
// search vectors lose their A^T A-conjugacy, when A is ill conditioned.  The least-squares
// solution then degrades (the normal equations are no longer solved accurately).  The ABS
// literature cures this with REPROJECTION: re-apply, in floating point, an operation that is the
// identity in exact arithmetic.  Spedicato-Xia (1994, sec. 5) report that "the best results have
// been obtained using a version of the implicit QR algorithm where the reprojection technique is
// applied both to the search and the scaling vectors" (Spedicato-Bodon 1992, Ricerca Operativa 22,
// 43-55 -- that paper is not available to us; the two operations below are derived from the ABS
// identities, and give the same errors as the original code with reprojection, DMSIA 24/2000):
//
//   * reprojection of the SEARCH vector:  p_i <- H_i^T p_i.
//     With H_1 = I the Abaffian is idempotent, H_i^T H_i^T = H_i^T, so in exact arithmetic
//     nothing changes (same idea as the modified Huang algorithm, Broyden 1985).  Using the
//     product form of H_i^T above, H_i^T y is applied as
//            for j = 1 .. i-1:   y <- y - p_j (u_j^T y) / delta_j
//     i.e. A p_i is made orthogonal to the previous scaling vectors once more ("twice is enough").
//
//   * reprojection of the SCALING vector:  v_i <- v_i - sum_j v_j (v_j^T v_i)/(v_j^T v_j)
//     (modified Gram-Schmidt against the previous v_j).  In exact arithmetic v_i is already
//     orthogonal to them, so again nothing changes.  The scaled ABS class allows ANY v_i with
//     v_i^T A p_i != 0, so all ABS properties (x_{i+1} solves the first i scaled equations, H_{i+1}
//     annihilates A^T v_1 .. A^T v_i) hold exactly for the reprojected v_i, and since the new v_i is
//     still A times a vector it stays in Range(A): after n steps V^T r = 0 with V spanning Range(A)
//     still means A^T r = 0, so the result is still the least-squares solution.
//
// Both need the previous vectors: reprojecting p_i uses the stored u_j = A^T v_j and p_j (an extra
// n^2 numbers), reprojecting v_i uses the stored v_j (m n numbers).  Each costs about as much as
// the step it repeats.
//
// WHAT REPROJECTION BUYS (measured, examples/benchmark_implicit_qr.cpp).  The solution x computed
// here uses the UPDATED residual (alpha_i = v_i^T r_i / delta_i), which makes the algorithm behave
// like modified Gram-Schmidt on the augmented matrix [A b]: its forward error is within a small
// factor of Householder QR whether or not the v_i stay orthogonal, and reprojection does not make
// it measurably better.  Reprojection of the scaling vectors matters for the FACTORS: with them
// the formula x = sum p_t (v_t^T b)/delta_t (ImplicitQrResult::solve, MP93 Algorithm 6) solves new
// right-hand sides as accurately as the original run; without it that formula loses everything
// once cond(A) exceeds about 1e8.
//
// THE GRAM-SCHMIDT FORM (option gram_schmidt).  Bodon's first published code of this algorithm (report
// DMSIA 89/14, Bergamo 1989) computes the same vectors with another arithmetic.  In exact arithmetic
//        v_k = A p_k = a_k - sum_{j<k} v_j (v_j^T a_k) / (v_j^T v_j)        (a_k = column k of A),
// so v_k can be obtained from the DATA by modified Gram-Schmidt instead of from the computed p_k.  Then
// delta_k = v_k^T v_k, and the step length comes from x itself, (u_k^T x - v_k^T b) / delta_k, not from
// an updated residual.  The product A p_k is saved.  The errors of p_k, which grow with cond(A), no
// longer enter v_k.  Measures in docs/ITERATIVE_REFINEMENT.md.
//
// RANK-DEFICIENT A.  If A p_k is (numerically) zero, p_k is a null vector of A: column k depends on
// the previous ones and the step is skipped (z = e_k cannot be used).  The result is then a
// least-squares solution of "basic" type (the components of skipped columns are zero).
// With the option min_norm it becomes the one of MINIMUM NORM: the skipped vectors p_k are a basis of
// Null(A), all the solutions are x + (combination of them), and the shortest is obtained by removing from
// x its projection on the null space.  This costs O(n (n - rank)^2), nothing when A has full rank.
// =============================================================================================
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "matrix.hpp"

namespace absla {

namespace detail {
// Removes from x its orthogonal projection on the space spanned by `basis` (independent vectors).  If they
// span Null(A), what remains is the shortest vector with the same A x.  Modified Gram-Schmidt, every
// projection done twice.
inline void remove_span(std::vector<Vector> basis, Vector& x) {
    std::size_t done = 0;                       // basis[0 .. done-1] is already orthonormal
    const auto project = [&](Vector& y) {
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t t = 0; t < done; ++t) {
                const double c = dot(basis[t], y);
                for (std::size_t j = 0; j < y.size(); ++j) y[j] -= c * basis[t][j];
            }
    };
    for (Vector& z : basis) {
        project(z);
        const double size = norm(z);
        for (double& t : z) t /= size;
        ++done;
    }
    project(x);
}
}  // namespace detail

struct ImplicitQrOptions {
    bool reproject_search = false;    // p_i <- H_i^T p_i            (see the header comment)
    bool reproject_scaling = false;   // v_i <- v_i - sum_j proj_{v_j}(v_i)
    // Column k is declared dependent when ||A p_k|| <= dep_tol * ||A e_k|| (numerical rank).
    double dep_tol = 1e-12;
    bool gram_schmidt = false;        // v_k from the column a_k and not from A p_k (see the header comment)
    bool min_norm = false;            // if rank < n, return the solution of minimum norm
};

struct ImplicitQrResult {
    Vector x;                                   // least-squares solution (exact if A x = b is solvable)
    std::size_t rank = 0;                       // number of independent columns used
    std::vector<std::size_t> dependent_columns; // columns skipped (A p_k ~ 0)
    std::vector<std::size_t> columns;           // columns[t] = column index of step t
    std::vector<Vector> P;                      // search vectors p_t (length n, p_t(columns[t]) = 1)
    std::vector<Vector> V;                      // scaling vectors v_t (length m), mutually orthogonal
    Vector delta;                               // delta_t = v_t^T A p_t
    std::vector<Vector> null_vectors;           // the p_k of the skipped columns: a basis of Null(A)

    // Least-squares solution for ANOTHER right-hand side, reusing the factors (MP93 Algorithm 6):
    // because the v_t are orthogonal and v_t^T A p_s = 0 for s != t, the scaled equations
    // decouple and
    //        x = sum_t p_t (v_t^T b) / delta_t           -- O(rank (m + n)) per right-hand side.
    // This formula is only as good as the ORTHOGONALITY of the computed v_t: on ill-conditioned
    // matrices it is useless unless the factors were computed with reproject_scaling = true
    // (see benchmark_implicit_qr).  The x returned by implicit_qr_least_squares itself does not
    // depend on orthogonality, because it is computed from the updated residual.
    Vector solve(const Vector& b) const {
        Vector x(P.empty() ? 0 : P[0].size(), 0.0);
        for (std::size_t t = 0; t < P.size(); ++t) {
            const double c = dot(V[t], b) / delta[t];
            for (std::size_t j = 0; j < x.size(); ++j) x[j] += c * P[t][j];
        }
        return x;
    }

    // max over t != s of |v_t^T v_s| / (||v_t|| ||v_s||): 0 in exact arithmetic.  O(rank^2 m).
    double orthogonality_loss() const {
        double worst = 0.0;
        for (std::size_t t = 0; t < V.size(); ++t)
            for (std::size_t s = 0; s < t; ++s) {
                const double d = std::fabs(dot(V[t], V[s])) / (norm(V[t]) * norm(V[s]));
                worst = std::max(worst, d);
            }
        return worst;
    }
};

// Least-squares solution of A x ~ b (m x n, any m) by the compact implicit QR algorithm.
inline ImplicitQrResult implicit_qr_least_squares(const Matrix& A, const Vector& b,
                                                  ImplicitQrOptions opt = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("absla::implicit_qr_least_squares: size of b != rows of A");

    ImplicitQrResult res;
    res.x.assign(n, 0.0);
    Vector r(m);                                 // r = A x - b, updated as r <- r - alpha A p
    for (std::size_t i = 0; i < m; ++i) r[i] = -b[i];

    // h[k] = H_i^T e_k for the columns not processed yet; h[k] starts as e_k and only its entries
    // at already processed column indices (and at k itself, which stays 1) are ever nonzero.
    std::vector<Vector> h(n, Vector(n, 0.0));
    for (std::size_t k = 0; k < n; ++k) h[k][k] = 1.0;

    // Column norms ||A e_k||, the reference for the dependence test.
    Vector colnorm(n, 0.0);
    const Matrix columns = transpose(A);
    for (std::size_t k = 0; k < n; ++k) colnorm[k] = norm(columns.row(k), m);

    std::vector<Vector> U;                       // U[t] = A^T v_t   (for reprojection of p)
    Vector& delta = res.delta;                   // delta[t] = u_t^T p_t = v_t^T A p_t
    Vector vv;                                   // vv[t] = v_t^T v_t
    std::vector<std::size_t> used;               // processed column indices, in order
    Vector y(m), u(n);

    for (std::size_t k = 0; k < n; ++k) {
        Vector p = h[k];

        // ---- reprojection of the search vector:  p <- H_k^T p  (product form) ----------------
        if (opt.reproject_search)
            for (std::size_t t = 0; t < res.P.size(); ++t) {
                const double c = dot(U[t], p) / delta[t];
                if (c != 0.0)
                    for (std::size_t j : used) p[j] -= c * res.P[t][j];   // p_t is zero elsewhere
            }

        // ---- y = A p  (p has nonzeros only at used columns and at k) ---------------------------
        if (opt.gram_schmidt) {                  // the same vector, from column k by modified Gram-Schmidt
            std::copy_n(columns.row(k), m, y.begin());
            for (std::size_t t = 0; t < res.V.size(); ++t) {
                const double c = dot(res.V[t], y) / vv[t];
                for (std::size_t i = 0; i < m; ++i) y[i] -= c * res.V[t][i];
            }
        } else {
            for (std::size_t i = 0; i < m; ++i) {
                const double* a = A.row(i);
                double s = a[k] * p[k];
                for (std::size_t j : used) s += a[j] * p[j];
                y[i] = s;
            }
        }
        if (norm(y) <= opt.dep_tol * std::max(colnorm[k], 1e-300)) {
            res.dependent_columns.push_back(k);  // A p = 0: column k depends on the previous ones
            res.null_vectors.push_back(std::move(p));
            continue;
        }

        // ---- scaling vector v = A p, optionally reprojected against the previous v_t ----------
        Vector v = y;
        if (opt.reproject_scaling)
            for (std::size_t t = 0; t < res.V.size(); ++t) {
                const double c = dot(res.V[t], v) / vv[t];
                if (c != 0.0)
                    for (std::size_t i = 0; i < m; ++i) v[i] -= c * res.V[t][i];
            }

        // ---- u = A^T v,  delta = u^T p = v^T A p --------------------------------------------
        std::fill(u.begin(), u.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            const double vi = v[i];
            if (vi == 0.0) continue;
            const double* a = A.row(i);
            for (std::size_t j = 0; j < n; ++j) u[j] += vi * a[j];
        }
        const double d = opt.gram_schmidt ? dot(v, v) : dot(u, p);   // = v^T y
        if (!detail::usable_denominator(d, 0.0) && (d != 0.0 || norm(v) * norm(y) < 1e-280))
            throw std::range_error("absla::implicit_qr_least_squares: squares of the data overflow or vanish, scale A");
        if (d == 0.0) { res.dependent_columns.push_back(k); continue; }

        // ---- step: satisfy the scaled equation v^T (A x - b) = 0 ------------------------------
        const double alpha = (opt.gram_schmidt ? dot(u, res.x) - dot(v, b) : dot(v, r)) / d;
        for (std::size_t j : used) res.x[j] -= alpha * p[j];
        res.x[k] -= alpha * p[k];
        if (!opt.gram_schmidt)
            for (std::size_t i = 0; i < m; ++i) r[i] -= alpha * y[i];

        // ---- Abaffian update on the remaining columns: h_l <- h_l - (u^T h_l / d) p ------------
        used.push_back(k);
        for (std::size_t l = k + 1; l < n; ++l) {
            Vector& hl = h[l];
            double c = u[l] * hl[l];
            for (std::size_t j : used) c += u[j] * hl[j];   // h_l is zero outside used and l
            c /= d;
            if (c == 0.0) continue;
            for (std::size_t j : used) hl[j] -= c * p[j];
        }
        Vector().swap(h[k]);                     // column k is done, free it

        res.P.push_back(std::move(p));
        res.V.push_back(std::move(v));
        delta.push_back(d);
        vv.push_back(dot(res.V.back(), res.V.back()));
        if (opt.reproject_search) U.push_back(u);
        res.columns.push_back(k);
        ++res.rank;
    }
    if (opt.min_norm && !res.null_vectors.empty()) detail::remove_span(res.null_vectors, res.x);
    return res;
}

}  // namespace absla
