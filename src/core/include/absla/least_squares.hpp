// least_squares.hpp - LEAST-SQUARES algorithms built from the ABS class (Phase 3).
//
// WHAT IS SOLVED
//   min_x || A x - b ||_2        A is m x n, any shape, any rank.
// When the solution is not unique (rank < n) we return the one of MINIMUM NORM.
//
// WHERE THE ALGORITHMS COME FROM
//   Spedicato & Bodon, "Solution of linear least squares via the ABS algorithm",
//   Mathematical Programming 58 (1993) 111-136 (key MP93 in papers/LITERATURE.md).  The numbering
//   "Algorithm 1..6" below follows that paper.
//
//   Alg 1  least_squares_extended_system() two-stage "extended system" with pivoted modified Huang:
//                                          works for ANY rank, gives the minimum-norm solution, but its
//                                          error grows like cond(A)^2 (see the function).
//   Alg 2  least_squares_abs(StewartHuang) Stewart-type scaling v_i = A e_i, z = s (Huang-like).
//   Alg 3  least_squares_abs(StewartCholesky) same scaling, z = w = e_i (implicit Gauss-Cholesky).
//   Alg 4  least_squares_abs(ImplicitQR)   v_i = A p_i, z = w = e_i  (implicit QR).
//          (Algs 2-4 need m >= n and FULL COLUMN RANK; they run n steps of the generic ABS engine.)
//   Alg 5  MgsFactorization                A = Q R by modified Gram-Schmidt on the columns, then
//                                          solves for any number of right-hand sides and gives the
//                                          pseudoinverse.  Handles rank deficiency.
//   Alg 6  least_squares_from_qr_factors() reuse the factors P, V of an implicit QR run for a new
//                                          right-hand side (forward substitution with V^T A P, robust
//                                          to the loss of orthogonality of the v_i; see below).
//
//   To solve one problem of any shape and rank call least_squares_min_norm(): it is Alg 5 with the
//   scaling of the data.  implicit_lx_least_squares() is a different method, convenient when m is close to
//   n: elimination plus a small system of m - rank equations (idea in Spedicato-Bodon, Abspack1, report
//   DMSIA 10/2004).  For more digits see iterative_refinement.hpp.
#pragma once
#include "core.hpp"
#include "implicit_lx.hpp"
#include "implicit_qr.hpp"
#include "subclasses.hpp"

namespace absla {

struct LeastSquaresResult {
    Vector x;                  // the (minimum-norm) least-squares solution
    std::size_t rank = 0;      // numerical rank found (when the algorithm detects it)
    double residual = 0;       // || A x - b ||
    std::string message;
};

// ---------------------------------------------------------------------------------------------
// huang_min_norm: the "modified Huang" method with ROW PIVOTING.
//
// Solves the CONSISTENT system  A x = b  (A is m x n) and returns its minimum-norm solution.
//
// Idea: keep an orthonormal basis q_1..q_t of the space spanned by the rows already used.  The
// current x always lies in that space, which is why it ends up with the smallest norm.
// To use row k we only need the part of the row ORTHOGONAL to that space, w_k = H a_k, because
//      x <- x - ((a_k . x - b_k) / (a_k . q)) q ,   q = w_k / ||w_k||.
// We update all remaining w_k incrementally (modified Gram-Schmidt, O(m n r) in total) and always
// pick the row where ||w_k|| / ||a_k|| is largest: this is the pivoting that decides the rank.
// Rows whose relative remainder is below `tol` are linearly dependent on the chosen ones.
// ---------------------------------------------------------------------------------------------
struct HuangResult {
    Vector x;
    std::size_t rank = 0;
    bool compatible = true;   // false if a dependent row had a non-zero residual
};

inline HuangResult huang_min_norm(const Matrix& A, const Vector& b, double dep_tol = 1e-10) {
    const std::size_t m = A.rows, n = A.cols;
    dep_tol = resolve_tol(dep_tol, m, n);   // negative (auto_tol) -> adaptive value
    HuangResult out;
    out.x.assign(n, 0.0);
    // Working copies W of the rows: W[k] = H a_k (starts as a_k, loses the q-components).
    std::vector<Vector> W(m, Vector(n));
    Vector arow_norm(m);
    std::vector<char> used(m, 0);
    for (std::size_t k = 0; k < m; ++k) {
        for (std::size_t j = 0; j < n; ++j) W[k][j] = A(k, j);
        arow_norm[k] = norm(A.row(k), n);
    }
    for (std::size_t step = 0; step < std::min(m, n); ++step) {
        // Pivot: the unused row with the largest relative orthogonal remainder.
        std::size_t best = m;
        double best_ratio = dep_tol;
        for (std::size_t k = 0; k < m; ++k) {
            if (used[k] || arow_norm[k] == 0) continue;
            const double ratio = norm(W[k]) / arow_norm[k];
            if (ratio > best_ratio) best_ratio = ratio, best = k;
        }
        if (best == m) break;                        // every remaining row is dependent
        used[best] = 1;
        Vector q = W[best];
        // Re-orthogonalise q against the previous directions would be needed only for badly
        // conditioned data; the incremental updates below already keep W orthogonal to them.
        const double nq = norm(q);
        for (double& t : q) t /= nq;
        // x <- x - ((a . x - b)/(a . q)) q   using the ORIGINAL row a.
        const double aq = dot(A.row(best), q.data(), n);
        const double viol = dot(A.row(best), out.x.data(), n) - b[best];
        for (std::size_t j = 0; j < n; ++j) out.x[j] -= (viol / aq) * q[j];
        ++out.rank;
        // Remove the new direction from all remaining working rows (twice: "reprojection").
        for (std::size_t k = 0; k < m; ++k) {
            if (used[k]) continue;
            for (int pass = 0; pass < 2; ++pass) {
                const double c = dot(W[k], q);
                for (std::size_t j = 0; j < n; ++j) W[k][j] -= c * q[j];
            }
        }
    }
    // Compatibility check of the rows that were never used.
    for (std::size_t k = 0; k < m; ++k) {
        if (used[k]) continue;
        const double scale = std::fabs(b[k]) + arow_norm[k] * norm(out.x);
        if (std::fabs(dot(A.row(k), out.x.data(), n) - b[k]) > 1e-8 * std::max(scale, 1e-300))
            out.compatible = false;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Algorithm 1: minimum-norm least squares by the EXTENDED SYSTEM
//        A^T y = A^T b      (y = projection of b onto range(A); consistent by construction)
//        A x = y            (consistent; take its minimum-norm solution)
// Each stage is solved by huang_min_norm.  No normal equations are formed in the sense of A^T A:
// A^T b is just a matrix-vector product.  Works for any shape and any rank.
//
// ACCURACY.  The error of y is about eps cond(A) ||y||, and the second stage multiplies it by cond(A) again:
// measured, 5e-7 for cond(A) = 1e6 and no correct digit at 1e10, where the other algorithms still have 7.
// It is kept because it is the published one; least_squares_min_norm() is the function to use.
// ---------------------------------------------------------------------------------------------
inline LeastSquaresResult least_squares_extended_system(const Matrix& A, const Vector& b, double dep_tol = 1e-10) {
    if (b.size() != A.rows) throw std::invalid_argument("least_squares_extended_system: size of b != rows of A");
    // A is multiplied by a power of 2, to keep A^T b and the squares of its entries from overflowing.
    const double f = detail::scale_to_one(norm(A.data));
    Matrix F = A;
    for (double& t : F.data) t *= f;
    HuangResult s1 = huang_min_norm(transpose(F), matTvec(F, b), dep_tol);   // y: min-norm solution of A^T y = A^T b
    HuangResult s2 = huang_min_norm(F, s1.x, dep_tol);                       // x: min-norm solution of A x = y
    LeastSquaresResult r;
    r.x = s2.x;
    for (double& t : r.x) t *= f;
    r.rank = s2.rank;
    r.residual = residual_norm(A, r.x, b);
    return r;
}

// ---------------------------------------------------------------------------------------------
// Algorithms 2-4: run n steps of the generic ABS engine with a scaling vector chosen so that the
// method solves the normal equations A^T A x = A^T b implicitly:
//        v_i = A e_i  (the i-th COLUMN of A)    -> a_i = A^T v_i  is column i of A^T A.
// ---------------------------------------------------------------------------------------------
enum class LsMethod {
    StewartHuang,      // Alg 2: z = s   (Huang-like)
    StewartCholesky,   // Alg 3: z = w = e_i  (implicit Gauss-Cholesky)
    ImplicitQR         // Alg 4: v_i = A p_i, z = w = e_i
};

inline LeastSquaresResult least_squares_abs(const Matrix& A, const Vector& b,
                                            LsMethod method = LsMethod::ImplicitQR,
                                            Options opt = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (m < n) throw std::invalid_argument("least_squares_abs: needs m >= n (use least_squares_min_norm)");
    Parameters prm;
    switch (method) {
        case LsMethod::StewartHuang:
            prm.name = "Stewart-modified Huang (MP93 alg 2)";
            prm.v = [](const State& st) { return matvec(st.A, unit(st.A.cols, std::min(st.executed, st.A.cols - 1))); };
            prm.z = [](const State& st) { return st.s; };
            break;
        case LsMethod::StewartCholesky:
            prm.name = "Stewart-implicit Gauss-Cholesky (MP93 alg 3)";
            prm.v = [](const State& st) { return matvec(st.A, unit(st.A.cols, std::min(st.executed, st.A.cols - 1))); };
            prm.z = [](const State& st) { return unit(st.A.cols, std::min(st.executed, st.A.cols - 1)); };
            break;
        case LsMethod::ImplicitQR:
            prm = params::implicit_qr();
            break;
    }
    GenericResult g = solve_generic(A, b, prm, opt, {}, n);
    LeastSquaresResult r;
    r.x = g.x;
    r.rank = g.rank;
    r.residual = residual_norm(A, r.x, b);
    r.message = g.message;
    return r;
}

// ---------------------------------------------------------------------------------------------
// Algorithm 6: least squares from the factors of an implicit QR run, for ANY right-hand side b
// (the factors P, V do not depend on the b0 used in the run).
// `g` must come from solve_generic(A, b0, params::implicit_qr(), opt, {}, n).
//
// MP93 writes this step with the orthogonality of the scaling vectors v_i = A p_i:
//        x = sum_i p_i (v_i . b) / (v_i . v_i)
// but the computed v_i lose their orthogonality when A is ill conditioned, and that formula
// then fails completely (relative error 0.4 at cond(A) = 1e8, 1e7 at 1e12; see
// docs/IMPLICIT_QR_BLOCK_HUANG.md).  This function instead REPLAYS the ABS steps with the
// stored vectors, i.e. it solves the lower-triangular system  (V^T A P) c = V^T b  by forward
// substitution, x = P c:
//        x = 0;   for i = 1..rank:   x <- x - p_i (u_i . x - v_i . b) / (u_i . p_i),   u_i = A^T v_i
// which is what the original run did and needs no orthogonality: it is as accurate as Householder
// QR up to cond(A) ~ 1e12 (error 1.3e-5 against 4.5e-6).  Cost O(rank (m + n)) per right-hand
// side, as before.  For still worse conditioning use the overload below with factors computed
// with reprojection of the scaling vectors (implicit_qr.hpp).
// ---------------------------------------------------------------------------------------------
inline Vector least_squares_from_qr_factors(const GenericResult& g, const Vector& b) {
    Vector x(g.P.empty() ? 0 : g.P[0].size(), 0.0);
    for (std::size_t i = 0; i < g.P.size(); ++i) {
        const double alpha = (dot(g.U[i], x) - dot(g.V[i], b)) / dot(g.U[i], g.P[i]);
        for (std::size_t j = 0; j < x.size(); ++j) x[j] -= alpha * g.P[i][j];
    }
    return x;
}

// Same, from the factors of the compact implicit QR (implicit_qr.hpp).  With
// reproject_scaling = true the v_i stay orthogonal to rounding and the MP93 formula is exact
// again: accurate up to cond(A) ~ 1e14-1e15 (see ImplicitQrResult::solve).
inline Vector least_squares_from_qr_factors(const ImplicitQrResult& f, const Vector& b) {
    return f.solve(b);
}

// ---------------------------------------------------------------------------------------------
// Algorithm 5: explicit factorisation A = Q R by MODIFIED GRAM-SCHMIDT on the columns.
//
// Q (m x r) has orthonormal columns, R (r x n) is "staircase upper triangular" with full row
// rank r = rank(A): a column of A that is (numerically) a combination of the previous ones adds
// nothing to Q and just gives a column of R.  Once factorised, any number of right-hand sides
// can be solved cheaply with solve(b):
//     A x = b in the LS sense  <=>  R x = Q^T b,   (r x n, full row rank),
// whose minimum-norm solution is returned (back-substitution when r = n, Huang's method
// otherwise).  pseudoinverse() applies solve() to the unit vectors.
// ---------------------------------------------------------------------------------------------
struct MgsFactorization {
    Matrix Q;                 // m x r
    Matrix R;                 // r x n
    std::size_t rank = 0;

    explicit MgsFactorization(const Matrix& A, double dep_tol = 1e-10) {
        const std::size_t m = A.rows, n = A.cols;
        dep_tol = resolve_tol(dep_tol, m, n);   // negative (auto_tol) -> adaptive value
        std::vector<Vector> q;              // orthonormal columns found so far
        std::vector<Vector> rcols(n);       // column j of R, length grows with q.size()
        for (std::size_t j = 0; j < n; ++j) {
            Vector v(m);
            for (std::size_t i = 0; i < m; ++i) v[i] = A(i, j);
            const double nv = norm(v);
            Vector rc(q.size(), 0.0);
            for (int pass = 0; pass < 2; ++pass)       // twice is enough (Kahan / Parlett)
                for (std::size_t t = 0; t < q.size(); ++t) {
                    const double c = dot(q[t], v);
                    rc[t] += c;
                    for (std::size_t i = 0; i < m; ++i) v[i] -= c * q[t][i];
                }
            const double rem = norm(v);
            if (nv > 0 && rem > dep_tol * nv) {             // independent column: a new q
                for (double& t : v) t /= rem;
                rc.push_back(rem);
                q.push_back(v);
            }
            rcols[j] = rc;
        }
        rank = q.size();
        Q = Matrix(m, rank);
        for (std::size_t t = 0; t < rank; ++t)
            for (std::size_t i = 0; i < m; ++i) Q(i, t) = q[t][i];
        R = Matrix(rank, n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t t = 0; t < rcols[j].size(); ++t) R(t, j) = rcols[j][t];
    }

    // Minimum-norm least-squares solution for the right-hand side b.
    Vector solve(const Vector& b) const {
        Vector c = matTvec(Q, b);                        // c = Q^T b
        if (rank == R.cols) {                            // full column rank: R is square upper triangular
            Vector x(rank);
            for (std::size_t i = rank; i-- > 0;) {
                double v = c[i];
                for (std::size_t j = i + 1; j < rank; ++j) v -= R(i, j) * x[j];
                x[i] = v / R(i, i);
            }
            return x;
        }
        // Rank-deficient: min-norm solution of R x = c.  The rows of R are independent (the rank has been
        // decided above), hence the tolerance 0.
        return huang_min_norm(R, c, 0.0).x;
    }

    // The Moore-Penrose pseudoinverse A^+ (n x m): column j is the solution for b = e_j.
    Matrix pseudoinverse() const {
        const std::size_t m = Q.rows, n = R.cols;
        Matrix X(n, m);
        for (std::size_t j = 0; j < m; ++j) {
            Vector x = solve(unit(m, j));
            for (std::size_t i = 0; i < n; ++i) X(i, j) = x[i];
        }
        return X;
    }
};

// ---------------------------------------------------------------------------------------------
// Minimum-norm least-squares solution, any shape and any rank: Algorithm 5 on data scaled by a power of 2.
// Error of the order of eps cond(A) when b is close to the range of A, as Householder QR.
// ---------------------------------------------------------------------------------------------
inline LeastSquaresResult least_squares_min_norm(const Matrix& A, const Vector& b, double dep_tol = 1e-10) {
    if (b.size() != A.rows) throw std::invalid_argument("least_squares_min_norm: size of b != rows of A");
    const double f = detail::scale_to_one(norm(A.data)), g = detail::scale_to_one(norm(b));
    Matrix F = A;
    Vector c = b;
    for (double& t : F.data) t *= f;
    for (double& t : c) t *= g;
    const MgsFactorization qr(F, dep_tol);
    LeastSquaresResult r;
    r.x = qr.solve(c);
    for (double& t : r.x) t = t * f / g;                 // (f A) x' = g b  ->  x = f x' / g
    r.rank = qr.rank;
    r.residual = residual_norm(A, r.x, b);
    return r;
}

// ---------------------------------------------------------------------------------------------
// Least squares by the IMPLICIT LX algorithm, any shape and any rank, minimum norm.
//
// One run of implicit LX chooses r = rank(A) independent rows A1 and gives  A1 P = L  (L triangular).
// The other q = m - r rows are combinations of them,  A2 = K A1  with  K = (A2 P) L^{-1}.  Hence
//        || A x - b ||^2 = || y - b1 ||^2 + || K y - b2 ||^2 ,      y = A1 x,
// and since A1 has independent rows every y can be reached.  The best y solves a SMALL system, the
// smaller of these two:
//        q equations:   (I + K K^T) w = b2 - K b1 ,   y = b1 + K^T w
//        r equations:   (I + K^T K) y = b1 + K^T b2
// Then  x = P L^{-1} y  solves A1 x = y, and removing its projection on Null(A) gives the minimum norm.
//
// The matrices I + K K^T are well conditioned as long as K is not large, whatever cond(A) is: A^T A is
// never formed.  But K can be large, because implicit LX takes the rows in the order given and may choose
// a poor A1 (entries above 1000 are common already for 60 x 20 random matrices, and cost 2 digits).  Hence
// the EXCHANGE of rows: while some |K(i,j)| > 2, dependent row i takes the place of the j-th chosen row.
// Each exchange multiplies the volume |det| of A1 by |K(i,j)| > 2, so the exchanges come to an end; then
// implicit LX runs again with the good rows first.
// COST: that of elimination, twice if rows were exchanged, plus O(r q min(q, r)).  Small when q is small.
// ---------------------------------------------------------------------------------------------
struct ImplicitLxLeastSquaresResult {
    Vector x;                                  // minimum-norm least-squares solution
    std::size_t rank = 0;
    double residual = 0;                       // || A x - b ||
    double growth = 0;                         // Frobenius norm of K
    std::size_t exchanges = 0;                 // rows exchanged to keep K small
    std::vector<std::size_t> dependent_rows;   // the rows of A2
};

namespace detail {
// K = (A2 P) L^{-1}: the rows A2 = s.dependent_rows of A written as combinations of the rows s.rows.
inline Matrix row_combinations(const Matrix& A, const ImplicitResult& s) {
    const std::size_t q = s.dependent_rows.size(), r = s.rank;
    Matrix K(q, r);
    for (std::size_t i = 0; i < q; ++i) {
        const double* a = A.row(s.dependent_rows[i]);
        const Vector d = matTvec(s.P, Vector(a, a + A.cols));
        for (std::size_t u = r; u-- > 0;) {            // K L = A2 P, from the last column
            double v = d[u];
            for (std::size_t w = u + 1; w < r; ++w) v -= K(i, w) * s.L(w, u);
            K(i, u) = v / s.L(u, u);
        }
    }
    return K;
}
}  // namespace detail

inline ImplicitLxLeastSquaresResult implicit_lx_least_squares(const Matrix& A, const Vector& b,
                                                              double dep_tol = 1e-10) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("implicit_lx_least_squares: size of b != rows of A");
    ImplicitLxLeastSquaresResult out;
    ImplicitOptions opt;
    opt.dep_tol = dep_tol;
    opt.factors = opt.null_space = true;
    // The right-hand side 0 makes the system compatible: only the factors are wanted here.
    ImplicitResult s = solve_implicit(A, Vector(m, 0.0), opt);
    if (!s.compatible) throw std::invalid_argument("implicit_lx_least_squares: A contains NaN or infinity");
    Matrix K = detail::row_combinations(A, s);
    const std::size_t max_exchanges = 10 * m;      // never reached in practice: a safeguard against rounding
    while (K.rows > 0 && K.cols > 0 && out.exchanges < max_exchanges) {
        std::size_t at = 0;
        for (std::size_t k = 1; k < K.data.size(); ++k)
            if (std::fabs(K.data[k]) > std::fabs(K.data[at])) at = k;
        const std::size_t i = at / K.cols, j = at % K.cols;
        const double pivot = K(i, j);
        if (!(std::fabs(pivot) > 2.0)) break;
        // Row i of A2 becomes row j of A1 and vice versa: a pivot step on K.
        const Vector row(K.row(i), K.row(i) + K.cols);
        for (std::size_t l = 0; l < K.rows; ++l) {
            const double f = (l == i ? 1.0 : K(l, j)) / pivot;
            for (std::size_t c = 0; c < K.cols; ++c)
                K(l, c) = c == j ? f : (l == i ? 0.0 : K(l, c)) - f * row[c];
        }
        std::swap(s.dependent_rows[i], s.rows[j]);
        ++out.exchanges;
    }
    std::vector<std::size_t> order = s.rows;           // order[k] = row of A at position k of the second run
    if (out.exchanges > 0) {
        order.insert(order.end(), s.dependent_rows.begin(), s.dependent_rows.end());
        Matrix B(m, n);
        for (std::size_t k = 0; k < m; ++k) std::copy_n(A.row(order[k]), n, B.row(k));
        s = solve_implicit(B, Vector(m, 0.0), opt);
        K = detail::row_combinations(B, s);
        for (std::size_t& t : s.rows) t = order[t];
        for (std::size_t& t : s.dependent_rows) t = order[t];
    }
    const std::size_t r = s.rank, q = s.dependent_rows.size();
    out.rank = r;
    out.dependent_rows = s.dependent_rows;
    std::sort(out.dependent_rows.begin(), out.dependent_rows.end());
    out.growth = norm(K.data);

    Vector y(r), b2(q);
    for (std::size_t t = 0; t < r; ++t) y[t] = b[s.rows[t]];                  // y = b1 for the moment
    for (std::size_t i = 0; i < q; ++i) b2[i] = b[s.dependent_rows[i]];
    if (q > 0 && r > 0) {
        const bool small_q = q <= r;
        Matrix M = small_q ? matmul(K, transpose(K)) : matmul(transpose(K), K);
        for (std::size_t i = 0; i < M.rows; ++i) M(i, i) += 1.0;
        if (small_q) {
            const Vector Kb = matvec(K, y);
            for (std::size_t i = 0; i < q; ++i) b2[i] -= Kb[i];
            const Vector add = matTvec(K, solve_implicit(M, b2).x);
            for (std::size_t t = 0; t < r; ++t) y[t] += add[t];
        } else {
            const Vector add = matTvec(K, b2);
            for (std::size_t t = 0; t < r; ++t) y[t] += add[t];
            y = solve_implicit(M, y).x;
        }
    }
    // x = P L^{-1} y: forward substitution, then a combination of the search directions.
    for (std::size_t t = 0; t < r; ++t) {
        for (std::size_t u = 0; u < t; ++u) y[t] -= s.L(t, u) * y[u];
        y[t] /= s.L(t, t);
    }
    out.x = r > 0 ? matvec(s.P, y) : Vector(n, 0.0);
    if (r < n) {
        const Matrix Zt = transpose(s.Z);
        std::vector<Vector> basis;
        for (std::size_t k = 0; k < Zt.rows; ++k) basis.emplace_back(Zt.row(k), Zt.row(k) + n);
        detail::remove_span(std::move(basis), out.x);
    }
    out.residual = residual_norm(A, out.x, b);
    return out;
}

}  // namespace absla
