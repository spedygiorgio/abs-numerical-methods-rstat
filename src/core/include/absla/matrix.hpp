// matrix.hpp - the tiny dense linear-algebra toolkit used by the whole library.
//
// WHY THIS FILE EXISTS
//   The ABS library is deliberately self-contained (no Eigen/LAPACK needed), so that the
//   algorithms can be read, studied and verified without any other dependency.  Everything
//   here is simple, readable code, not tuned for speed.
//
// CONVENTIONS USED EVERYWHERE IN THE LIBRARY
//   * Indices are 0-based in the code (the papers use 1-based indices: "step i" in a paper
//     is step i-1 here).
//   * A matrix is stored ROW-MAJOR: element (i,j) lives at data[i*cols + j].
//   * A "Vector" is a plain std::vector<double>.
//   * The linear system is always  A x = b  with A of size m x n  (m equations, n unknowns).
//     The i-th equation is  a_i^T x = b_i,  where a_i^T is the i-th ROW of A.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace absla {

using Vector = std::vector<double>;

// A dense matrix of doubles, row-major.
struct Matrix {
    std::size_t rows = 0, cols = 0;
    std::vector<double> data;  // row-major storage, size rows*cols

    Matrix() = default;
    // Matrix with r rows and c columns, every entry set to v.
    Matrix(std::size_t r, std::size_t c, double v = 0.0) : rows(r), cols(c), data(size(r, c), v) {}

    // r * c, refusing sizes whose product does not fit: it would wrap around to a small number.
    static std::size_t size(std::size_t r, std::size_t c) {
        if (c != 0 && r > static_cast<std::size_t>(-1) / c) throw std::length_error("absla::Matrix: too large");
        return r * c;
    }

    // The n x n identity matrix.
    static Matrix identity(std::size_t n) {
        Matrix I(n, n);
        for (std::size_t i = 0; i < n; ++i) I(i, i) = 1.0;
        return I;
    }
    // Element access: M(i,j) is the entry in row i, column j (0-based).
    double& operator()(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
    // Pointer to the first element of row i (the row is contiguous in memory).
    // Not &data[i * cols]: with zero columns that element does not exist.
    const double* row(std::size_t i) const { return data.data() + i * cols; }
    double* row(std::size_t i) { return data.data() + i * cols; }
};

// ---- basic vector operations -------------------------------------------------------------

// Inner product  a^T b  of two arrays of length n.
inline double dot(const double* a, const double* b, std::size_t n) {
    double s = 0.0;
    for (std::size_t k = 0; k < n; ++k) s += a[k] * b[k];
    return s;
}
inline double dot(const Vector& a, const Vector& b) { return dot(a.data(), b.data(), a.size()); }

// Euclidean (2-)norm of an array of length n.
// The squares of numbers above about 1e154 overflow and those of numbers below about 1e-162 vanish.  Then
// every "dependent equation" test of the library would see an infinite or a zero norm and discard a good
// equation, so in that case (rare, hence no cost otherwise) the sum is repeated on scaled numbers.
inline double norm(const double* a, std::size_t n) {
    const double s = dot(a, a, n);
    if (s > 1e-280 && s < 1e+300) return std::sqrt(s);
    double big = 0.0, scaled = 0.0;
    for (std::size_t k = 0; k < n; ++k) big = std::fabs(a[k]) > big ? std::fabs(a[k]) : big;
    if (std::isnan(s) || big == 0.0 || std::isinf(big)) return std::sqrt(s);
    for (std::size_t k = 0; k < n; ++k) scaled += (a[k] / big) * (a[k] / big);
    return big * std::sqrt(scaled);
}
inline double norm(const Vector& a) { return norm(a.data(), a.size()); }

// Norm of the entries a[k] with k in `index` only.
inline double norm_at(const Vector& a, const std::vector<std::size_t>& index) {
    double s = 0.0;
    for (std::size_t k : index) s += a[k] * a[k];
    if (s > 1e-280 && s < 1e+300) return std::sqrt(s);
    Vector part;
    for (std::size_t k : index) part.push_back(a[k]);
    return norm(part);
}

// The k-th unit vector e_k of R^n (1 in position k, 0 elsewhere).
inline Vector unit(std::size_t n, std::size_t k) {
    Vector e(n, 0.0);
    e[k] = 1.0;
    return e;
}

// ---- matrix/vector products ------------------------------------------------------------------

// y = A x   (x has A.cols entries, y has A.rows entries)
inline Vector matvec(const Matrix& A, const Vector& x) {
    Vector y(A.rows);
    for (std::size_t i = 0; i < A.rows; ++i) y[i] = dot(A.row(i), x.data(), A.cols);
    return y;
}

// y = A^T x  (x has A.rows entries, y has A.cols entries)
inline Vector matTvec(const Matrix& A, const Vector& x) {
    Vector y(A.cols, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double xi = x[i];
        if (xi == 0.0) continue;  // skipping zeros saves work on sparse-ish vectors
        const double* ai = A.row(i);
        for (std::size_t j = 0; j < A.cols; ++j) y[j] += xi * ai[j];
    }
    return y;
}

// The transpose of A.
inline Matrix transpose(const Matrix& A) {
    Matrix T(A.cols, A.rows);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = 0; j < A.cols; ++j) T(j, i) = A(i, j);
    return T;
}

// The product A*B (plain triple loop; used only for small checks and test data).
inline Matrix matmul(const Matrix& A, const Matrix& B) {
    if (A.cols != B.rows) throw std::invalid_argument("absla::matmul: dimension mismatch");
    Matrix C(A.rows, B.cols);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t k = 0; k < A.cols; ++k) {
            const double aik = A(i, k);
            if (aik == 0.0) continue;
            for (std::size_t j = 0; j < B.cols; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}

// Euclidean norm of the residual  ||A x - b||.
inline double residual_norm(const Matrix& A, const Vector& x, const Vector& b) {
    Vector r = matvec(A, x);
    for (std::size_t i = 0; i < A.rows; ++i) r[i] -= b[i];
    return norm(r);
}

// Older code (and some examples) call these through the "detail" namespace.
namespace detail {
using absla::dot;
using absla::norm;

// A power of 2 close to 1/size (1 if size is 0 or not finite).  Multiplying by it brings the data close to 1
// without any rounding error.
inline double scale_to_one(double size) {
    if (!(size > 0) || !std::isfinite(size)) return 1.0;
    const int e = std::ilogb(size);
    return std::ldexp(1.0, e > 1000 ? -1000 : e < -1000 ? 1000 : -e);
}

// Size of the terms of  v^T b.  Not ||v|| ||b||: with v = e_i a large b_j of another equation would hide a
// violation of equation i.
inline double rhs_size(const Vector& v, const Vector& b) {
    double s = 0.0;
    for (std::size_t k = 0; k < v.size(); ++k) s += std::fabs(v[k] * b[k]);
    return s;
}

// A denominator of an ABS step: it must not vanish with respect to the size of its factors.  The products of
// numbers above about 1e154 overflow and those of numbers below 1e-146 lose digits: also then it is not usable.
inline bool usable_denominator(double value, double size) {
    return std::isfinite(value) && std::fabs(value) > 1e-292 && !(std::fabs(value) <= 1e-14 * size);
}

// A dependent equation  a^T x = beta  holds at x if its violation  a^T x - beta  is negligible with respect
// to the size of its terms, |beta| + ||a|| ||x||.  Numbers that overflow never count as "it holds".
// largest_x is the largest ||x|| met on the way: if x started far away and ended near zero (b = 0, for
// example), its rounding errors are those of the start, and must not be taken for a contradiction.
inline bool equation_holds(double violation, double beta, double norm_a, double norm_x, double res_tol,
                           double largest_x = 0.0) {
    const double scale = std::fabs(beta) + norm_a * norm_x, noise = 1e-13 * norm_a * largest_x;
    return std::isfinite(scale) && std::fabs(violation) <= res_tol * (scale > 1e-300 ? scale : 1e-300) + noise;
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// ADAPTIVE (automatic) rank-detection tolerance.
//
// Every ABS method must decide when an equation (or a column) is "dependent" on the previous
// ones, i.e. when the part of it that is NEW is rounding noise.  A fixed tolerance such as 1e-10
// is a poor choice: too loose for very ill-conditioned matrices (it throws away information that
// is still meaningful) and, for huge matrices, too tight.  Rounding noise grows slowly with the
// size of the problem, so the standard choice in numerical linear algebra (e.g. LAPACK's rcond,
// MATLAB's rank) is a multiple of  machine epsilon * (a size factor).
//
// Pass  absla::auto_tol  (any negative number) wherever a tolerance is asked, and the library
// replaces it with   10 * eps * sqrt(max(m, n))   (eps = 2.2e-16; about 1e-14 for n = 100).
// Passing a positive number keeps the old behaviour (it is used as given).
//
// Use it for matrices of FULL rank that may be very ill-conditioned.  When equations are really
// dependent it is too small: their rounding noise is amplified by the previous steps, and the rank
// comes out too large in 1 case out of 10 for 40 x 40 matrices of rank 20, and more often for larger
// ones.  There the default 1e-10 is safer; the compiled library uses 1e-11 (see src/kernels.cpp).
// ---------------------------------------------------------------------------------------------
inline constexpr double auto_tol = -1.0;
inline double resolve_tol(double tol, std::size_t m, std::size_t n) {
    if (tol >= 0) return tol;
    const double eps = 2.220446049250313e-16;
    return 10.0 * eps * std::sqrt(static_cast<double>(std::max(m, n)));
}

}  // namespace absla
