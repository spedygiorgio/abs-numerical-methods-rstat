// incomplete_cholesky.hpp - a preconditioner for symmetric positive definite sparse matrices:  M = L L^T, close to G.
//
// WHY IT IS HERE: ABS METHODS WITH H_1 = M^{-1}
//   The iterative methods of the class (krylov.hpp) and the projected conjugate gradients (kkt_sparse.hpp) start from
//   H_1 = I.  Any nonsingular H_1 is allowed, and H_1 = M^{-1} is the classical preconditioning.  There is no need of other
//   algorithms: with M = L L^T the method with H_1 = M^{-1} on  G p = g  is the method with H_1 = I on
//        (L^{-1} G L^{-T}) u = L^{-1} g ,      p = L^{-T} u ,
//   (Abaffy-Spedicato 1989: an ABS method with H_1 = L^{-T} L^{-1} generates the iterates of the one with H_1 = I after the
//   change of variable).  PreconditionedMatrix is that matrix, known through its products.
//
// THE FACTORIZATION  (Lin and More', SIAM J. Sci. Comput. 21, 1999, 24-45)
//   Column by column; of each column of L only the largest elements are kept: as many as the column of G has, plus `fill`.
//   So the memory is known in advance, about nnz(G)/2 + n fill numbers.  G is first scaled to unit diagonal.  An incomplete
//   factorization may meet a pivot that is not positive although G is positive definite: then it starts again from
//   G + shift I, with a larger shift each time.
//   The sum of the elements dropped can be put back on the diagonal ("modified" factorization, Gustafsson 1978).  On
//   discretised elliptic equations the iterations then grow like n^(1/4) and not n^(1/2).
#pragma once
#include "sparse.hpp"

namespace absla {

struct IncompleteCholeskyOptions {
    std::size_t fill = 5;      // elements kept in each column of L, besides as many as in the column of G
    double modified = 0.95;    // part of the dropped elements that is put on the diagonal, from 0 to 1.  Only in the first
                               // attempt: if it meets a bad pivot this correction does not suit G, and is abandoned
    int max_shifts = 12;       // attempts with a positive shift: 1e-3, 2e-3, 4e-3 ...
};

struct IncompleteCholesky {
    std::size_t n = 0;
    bool ok = false;                     // false: G has a diagonal element <= 0, or no shift was enough
    double shift = 0;                    // the shift used, relative to the diagonal
    // L by columns; the diagonal is the first element of each column.
    std::vector<std::size_t> col_ptr, row;
    std::vector<double> val;

    std::size_t nnz() const { return val.size(); }
    // x <- L^{-1} x
    void solve_L(double* x) const {
        for (std::size_t j = 0; j < n; ++j) {
            const double t = x[j] /= val[col_ptr[j]];
            for (std::size_t q = col_ptr[j] + 1; q < col_ptr[j + 1]; ++q) x[row[q]] -= t * val[q];
        }
    }
    // x <- L^{-T} x
    void solve_LT(double* x) const {
        for (std::size_t j = n; j-- > 0;) {
            double t = x[j];
            for (std::size_t q = col_ptr[j] + 1; q < col_ptr[j + 1]; ++q) t -= val[q] * x[row[q]];
            x[j] = t / val[col_ptr[j]];
        }
    }
    // x <- L^T x
    void multiply_LT(double* x) const {
        for (std::size_t j = 0; j < n; ++j) {
            double t = 0;
            for (std::size_t q = col_ptr[j]; q < col_ptr[j + 1]; ++q) t += val[q] * x[row[q]];
            x[j] = t;
        }
    }
};

namespace detail {

// One attempt.  s_i = 1 / sqrt(g_ii) is the scaling.  Returns false at the first pivot that is not positive.
inline bool try_incomplete_cholesky(const SparseMatrix& G, const Vector& s, double shift, double modified,
                                    const IncompleteCholeskyOptions& opt, IncompleteCholesky& F) {
    const std::size_t n = G.rows, none = n;
    F.col_ptr.assign(1, 0);
    F.row.clear();
    F.val.clear();
    Vector w(n, 0.0), diagonal(n, 1.0 + shift);
    std::vector<char> in(n, 0);
    std::vector<std::size_t> pattern;
    // The columns k < j with l_jk != 0 are in a list that starts at head[j]; first[k] is the position of l_jk.
    std::vector<std::size_t> head(n, none), next(n, none), first(n, 0);
    for (std::size_t j = 0; j < n; ++j) {
        // ---- column j of the scaled matrix, below the diagonal (G is symmetric: it is row j) -----------
        pattern.clear();
        for (std::size_t q = G.row_ptr[j]; q < G.row_ptr[j + 1]; ++q)
            if (const std::size_t i = G.col[q]; i > j) {
                w[i] = G.val[q] * s[i] * s[j];
                in[i] = 1;
                pattern.push_back(i);
            }
        const std::size_t keep = pattern.size() + opt.fill;
        // ---- minus the products with the previous columns ------------------------------------------------
        for (std::size_t k = head[j]; k != none;) {
            const std::size_t after = next[k], begin = first[k], end = F.col_ptr[k + 1];
            const double ljk = F.val[begin];
            for (std::size_t q = begin + 1; q < end; ++q) {
                const std::size_t i = F.row[q];
                if (!in[i]) in[i] = 1, w[i] = 0, pattern.push_back(i);
                w[i] -= ljk * F.val[q];
            }
            if (begin + 1 < end) {                       // column k is needed again at its next row
                first[k] = begin + 1;
                next[k] = head[F.row[begin + 1]];
                head[F.row[begin + 1]] = k;
            }
            k = after;
        }
        // NaN has no order: std::nth_element could leave the array.  The factorization has failed anyway.
        for (std::size_t i : pattern)
            if (!std::isfinite(w[i])) return false;
        // ---- the largest elements ---------------------------------------------------------------------------
        if (pattern.size() > keep) {
            const auto larger = [&](std::size_t a, std::size_t b) { return std::fabs(w[a]) > std::fabs(w[b]); };
            std::nth_element(pattern.begin(), pattern.begin() + static_cast<std::ptrdiff_t>(keep), pattern.end(), larger);
            for (std::size_t t = keep; t < pattern.size(); ++t) {
                const std::size_t i = pattern[t];
                diagonal[i] += modified * w[i];
                diagonal[j] += modified * w[i];
                in[i] = 0;
            }
            pattern.resize(keep);
        }
        if (!(diagonal[j] > 1e-10)) {
            for (std::size_t i : pattern) in[i] = 0;
            return false;
        }
        std::sort(pattern.begin(), pattern.end());
        const double pivot = std::sqrt(diagonal[j]);
        F.row.push_back(j);
        F.val.push_back(pivot);
        for (std::size_t i : pattern) {
            in[i] = 0;
            if (w[i] == 0) continue;
            const double l = w[i] / pivot;
            diagonal[i] -= l * l;
            F.row.push_back(i);
            F.val.push_back(l);
        }
        F.col_ptr.push_back(F.val.size());
        first[j] = F.col_ptr[j] + 1;
        if (first[j] < F.col_ptr[j + 1]) next[j] = head[F.row[first[j]]], head[F.row[first[j]]] = j;
    }
    return true;
}

}  // namespace detail

// G must be symmetric with both triangles stored; only the upper one is read.
inline IncompleteCholesky incomplete_cholesky(const SparseMatrix& G, const IncompleteCholeskyOptions& opt = {}) {
    if (G.rows != G.cols) throw std::invalid_argument("absla::incomplete_cholesky: the matrix must be square");
    IncompleteCholesky F;
    F.n = G.rows;
    Vector s(F.n, 0.0);
    for (std::size_t i = 0; i < F.n; ++i) {
        for (std::size_t q = G.row_ptr[i]; q < G.row_ptr[i + 1]; ++q)
            if (G.col[q] == i) s[i] = G.val[q];
        if (!(s[i] > 0)) return F;
        s[i] = 1 / std::sqrt(s[i]);
    }
    F.ok = opt.modified != 0 && detail::try_incomplete_cholesky(G, s, 0.0, opt.modified, opt, F);
    for (int attempt = 0; attempt <= opt.max_shifts && !F.ok; ++attempt) {
        F.shift = attempt == 0 ? 0.0 : 1e-3 * std::ldexp(1.0, attempt - 1);
        F.ok = detail::try_incomplete_cholesky(G, s, F.shift, 0.0, opt, F);
    }
    if (!F.ok) return F;
    for (std::size_t j = 0; j < F.n; ++j)                // back to the original scale:  L <- D^{1/2} L
        for (std::size_t q = F.col_ptr[j]; q < F.col_ptr[j + 1]; ++q) F.val[q] /= s[F.row[q]];
    return F;
}

// The matrix  L^{-1} G L^{-T}, for the methods of krylov.hpp.  Usage:
//      PreconditionedMatrix P{G, F};
//      IterativeResult r = abs_cg(P, P.rhs(g));   Vector p = P.solution(r.x);
struct PreconditionedMatrix {
    const SparseMatrix& G;
    const IncompleteCholesky& F;
    std::size_t rows, cols;
    PreconditionedMatrix(const SparseMatrix& G_, const IncompleteCholesky& F_) : G(G_), F(F_), rows(G_.rows), cols(G_.cols) {}
    Vector rhs(Vector g) const { F.solve_L(g.data()); return g; }              // L^{-1} g
    Vector solution(Vector u) const { F.solve_LT(u.data()); return u; }        // L^{-T} u
};
inline Vector matvec(const PreconditionedMatrix& P, const Vector& u) { return P.rhs(matvec(P.G, P.solution(u))); }
inline Vector matTvec(const PreconditionedMatrix& P, const Vector& u) { return matvec(P, u); }   // symmetric

}  // namespace absla
