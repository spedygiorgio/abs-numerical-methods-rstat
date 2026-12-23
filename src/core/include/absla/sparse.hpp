// sparse.hpp - a small SPARSE matrix type (CSR, "compressed sparse rows") and test problems.
//
// WHY CSR (rows) AND NOT CSC (columns)?
//   ABS methods process the system ONE EQUATION AT A TIME: step i needs the i-th row a_i of A.
//   Compressed Sparse Row storage keeps each row contiguous, so reading equation i costs only
//   its number of non-zeros.  (Most sparse LU codes prefer columns; ABS prefers rows.)
//
// LAYOUT of a CSR matrix with m rows and nnz non-zeros
//   row_ptr  (m+1 integers)  the non-zeros of row i are positions row_ptr[i] .. row_ptr[i+1]-1
//   col      (nnz integers)  column index of each non-zero, increasing inside a row
//   val      (nnz doubles)   the value of each non-zero
//   Example:  [[4 0 1],[0 3 0]]  ->  row_ptr = {0,2,3}, col = {0,2,1}, val = {4,1,3}.
//
// WHAT IS HERE
//   * SparseMatrix with matrix-vector products y = A x and y = A^T x (what Krylov methods need),
//     conversion to/from the dense Matrix of matrix.hpp, and construction from (i,j,v) triplets.
//   * read_matrix_market / write_matrix_market: the text format of the SuiteSparse Matrix
//     Collection (https://sparse.tamu.edu), so real-world matrices can be tested.
//   * Generators of standard test problems: 2D Poisson, 2D convection-diffusion, banded and
//     random sparse matrices.
#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <tuple>

#include "matrix.hpp"

namespace absla {

struct SparseMatrix {
    std::size_t rows = 0, cols = 0;
    std::vector<std::size_t> row_ptr{0};  // size rows+1
    std::vector<std::size_t> col;         // size nnz
    std::vector<double> val;              // size nnz

    std::size_t nnz() const { return val.size(); }

    // Build from a list of (row, column, value) triplets in any order.  Duplicated entries are
    // SUMMED (the usual convention, handy when assembling finite-element/difference matrices);
    // explicit zeros are dropped.
    static SparseMatrix from_triplets(std::size_t m, std::size_t n,
                                      std::vector<std::tuple<std::size_t, std::size_t, double>> t) {
        std::sort(t.begin(), t.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) < std::get<0>(b)
                                                    : std::get<1>(a) < std::get<1>(b);
        });
        SparseMatrix S;
        if (m + 1 == 0) throw std::length_error("absla::SparseMatrix::from_triplets: too many rows");  // m + 1 would wrap
        S.rows = m;
        S.cols = n;
        S.row_ptr.assign(m + 1, 0);
        for (std::size_t q = 0; q < t.size();) {
            const auto [i, j, v0] = t[q];
            if (i >= m || j >= n) throw std::out_of_range("absla::SparseMatrix::from_triplets: index out of range");
            double v = v0;
            std::size_t q2 = q + 1;
            while (q2 < t.size() && std::get<0>(t[q2]) == i && std::get<1>(t[q2]) == j) v += std::get<2>(t[q2++]);
            if (v != 0.0) {
                S.col.push_back(j);
                S.val.push_back(v);
                ++S.row_ptr[i + 1];
            }
            q = q2;
        }
        for (std::size_t i = 0; i < m; ++i) S.row_ptr[i + 1] += S.row_ptr[i];  // counts -> offsets
        return S;
    }

    // Dense -> sparse (entries with |a_ij| <= drop are left out).
    static SparseMatrix from_dense(const Matrix& A, double drop = 0.0) {
        SparseMatrix S;
        S.rows = A.rows;
        S.cols = A.cols;
        S.row_ptr.assign(A.rows + 1, 0);
        for (std::size_t i = 0; i < A.rows; ++i) {
            for (std::size_t j = 0; j < A.cols; ++j)
                if (std::fabs(A(i, j)) > drop) S.col.push_back(j), S.val.push_back(A(i, j));
            S.row_ptr[i + 1] = S.val.size();
        }
        return S;
    }

    Matrix to_dense() const {
        Matrix A(rows, cols);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t q = row_ptr[i]; q < row_ptr[i + 1]; ++q) A(i, col[q]) = val[q];
        return A;
    }

    // Euclidean norm of row i (used by the dependency tests of ABS).
    double row_norm(std::size_t i) const {
        return norm(val.data() + row_ptr[i], row_ptr[i + 1] - row_ptr[i]);
    }
    // a_i^T x for the i-th row (cost: non-zeros of the row).
    double row_dot(std::size_t i, const double* x) const {
        double s = 0.0;
        for (std::size_t q = row_ptr[i]; q < row_ptr[i + 1]; ++q) s += val[q] * x[col[q]];
        return s;
    }
    // Frobenius norm, a cheap estimate of the size of A.
    double frobenius_norm() const {
        return norm(val);
    }
    bool is_symmetric(double tol = 0.0) const {
        if (rows != cols) return false;
        // compare with the transpose built through triplets
        std::vector<std::tuple<std::size_t, std::size_t, double>> t;
        t.reserve(nnz());
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t q = row_ptr[i]; q < row_ptr[i + 1]; ++q) t.emplace_back(col[q], i, val[q]);
        const SparseMatrix T = from_triplets(cols, rows, std::move(t));
        if (T.row_ptr != row_ptr || T.col != col) return false;
        for (std::size_t q = 0; q < val.size(); ++q)
            if (std::fabs(T.val[q] - val[q]) > tol * std::max(1.0, std::fabs(val[q]))) return false;
        return true;
    }
};

// y = A x  for a sparse A: cost O(nnz).
inline Vector matvec(const SparseMatrix& A, const Vector& x) {
    Vector y(A.rows);
    for (std::size_t i = 0; i < A.rows; ++i) y[i] = A.row_dot(i, x.data());
    return y;
}
// y = A^T x: every row i adds x_i a_i to y (no transpose has to be stored).
inline Vector matTvec(const SparseMatrix& A, const Vector& x) {
    Vector y(A.cols, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double xi = x[i];
        if (xi == 0.0) continue;
        for (std::size_t q = A.row_ptr[i]; q < A.row_ptr[i + 1]; ++q) y[A.col[q]] += xi * A.val[q];
    }
    return y;
}

// ---------------------------------------------------------------------------------------------
// Matrix Market (coordinate format), the format of the SuiteSparse Matrix Collection.
//   Supports "real"/"integer"/"pattern" fields and "general"/"symmetric"/"skew-symmetric"
//   symmetry (the stored triangle is mirrored).  Indices in the file are 1-based.
// ---------------------------------------------------------------------------------------------
inline SparseMatrix read_matrix_market(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("absla::read_matrix_market: cannot open " + path);
    std::string line;
    std::getline(in, line);
    std::string lower = line;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    if (lower.find("%%matrixmarket") != 0 || lower.find("coordinate") == std::string::npos)
        throw std::runtime_error("absla::read_matrix_market: only the 'coordinate' format is supported");
    if (lower.find("complex") != std::string::npos)
        throw std::runtime_error("absla::read_matrix_market: complex matrices are not supported");
    const bool pattern = lower.find("pattern") != std::string::npos;
    const bool symmetric = lower.find(" symmetric") != std::string::npos;
    const bool skew = lower.find("skew-symmetric") != std::string::npos;
    while (std::getline(in, line))  // skip the comment lines
        if (!line.empty() && line[0] != '%') break;
    std::size_t m = 0, n = 0, entries = 0;
    if (!(std::istringstream(line) >> m >> n >> entries))
        throw std::runtime_error("absla::read_matrix_market: the line with the sizes is missing or wrong");
    std::vector<std::tuple<std::size_t, std::size_t, double>> t;
    t.reserve((symmetric || skew) ? 2 * entries : entries);
    for (std::size_t e = 0; e < entries; ++e) {
        std::size_t i, j;
        double v = 1.0;
        in >> i >> j;
        if (!pattern) in >> v;
        if (!in) throw std::runtime_error("absla::read_matrix_market: file ended early");
        t.emplace_back(i - 1, j - 1, v);
        if ((symmetric || skew) && i != j) t.emplace_back(j - 1, i - 1, skew ? -v : v);
    }
    return SparseMatrix::from_triplets(m, n, std::move(t));
}

inline void write_matrix_market(const SparseMatrix& A, const std::string& path) {
    std::ofstream out(path);
    out << "%%MatrixMarket matrix coordinate real general\n";
    out << A.rows << " " << A.cols << " " << A.nnz() << "\n";
    out.precision(17);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t q = A.row_ptr[i]; q < A.row_ptr[i + 1]; ++q)
            out << i + 1 << " " << A.col[q] + 1 << " " << A.val[q] << "\n";
}

// ---------------------------------------------------------------------------------------------
// TEST PROBLEMS
// ---------------------------------------------------------------------------------------------
namespace problems {

// 2D Poisson equation -Laplace(u) = f on the unit square, 5-point finite differences on a
// k x k interior grid (n = k^2 unknowns, natural row-by-row numbering).  Symmetric positive
// definite, condition number about 0.4 k^2: the standard model problem for CG.
// Each row: 4 on the diagonal, -1 for the (up to four) neighbours.  Bandwidth k.
inline SparseMatrix poisson2d(std::size_t k) {
    std::vector<std::tuple<std::size_t, std::size_t, double>> t;
    const std::size_t n = k * k;
    t.reserve(5 * n);
    for (std::size_t gy = 0; gy < k; ++gy)
        for (std::size_t gx = 0; gx < k; ++gx) {
            const std::size_t i = gy * k + gx;
            t.emplace_back(i, i, 4.0);
            if (gx > 0) t.emplace_back(i, i - 1, -1.0);
            if (gx + 1 < k) t.emplace_back(i, i + 1, -1.0);
            if (gy > 0) t.emplace_back(i, i - k, -1.0);
            if (gy + 1 < k) t.emplace_back(i, i + k, -1.0);
        }
    return SparseMatrix::from_triplets(n, n, std::move(t));
}

// 2D convection-diffusion  -Laplace(u) + beta (u_x + u_y) = f  on a k x k grid, centred
// differences, mesh size h = 1/(k+1).  peclet = beta h / 2 measures how NON-symmetric the matrix
// is: 0 gives Poisson, values near or above 1 give a strongly nonsymmetric (and, for centred
// differences, no longer diagonally dominant) matrix.  The standard nonsymmetric test for GMRES.
inline SparseMatrix convection_diffusion2d(std::size_t k, double peclet) {
    std::vector<std::tuple<std::size_t, std::size_t, double>> t;
    const std::size_t n = k * k;
    t.reserve(5 * n);
    for (std::size_t gy = 0; gy < k; ++gy)
        for (std::size_t gx = 0; gx < k; ++gx) {
            const std::size_t i = gy * k + gx;
            t.emplace_back(i, i, 4.0);
            // scaled by h^2:  -1 -/+ peclet  for the west/east (south/north) neighbour
            if (gx > 0) t.emplace_back(i, i - 1, -1.0 - peclet);
            if (gx + 1 < k) t.emplace_back(i, i + 1, -1.0 + peclet);
            if (gy > 0) t.emplace_back(i, i - k, -1.0 - peclet);
            if (gy + 1 < k) t.emplace_back(i, i + k, -1.0 + peclet);
        }
    return SparseMatrix::from_triplets(n, n, std::move(t));
}

// A random BANDED n x n matrix: entries a_ij for |i-j| <= half_bandwidth, uniform in [-1,1],
// plus `shift` on the diagonal (shift > 2*half_bandwidth makes it diagonally dominant).
inline SparseMatrix banded(std::size_t n, std::size_t half_bandwidth, unsigned seed, double shift = 0.0) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::vector<std::tuple<std::size_t, std::size_t, double>> t;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lo = i >= half_bandwidth ? i - half_bandwidth : 0;
        const std::size_t hi = std::min(n - 1, i + half_bandwidth);
        for (std::size_t j = lo; j <= hi; ++j) t.emplace_back(i, j, U(gen) + (i == j ? shift : 0.0));
    }
    return SparseMatrix::from_triplets(n, n, std::move(t));
}

// A random sparse m x n matrix with about `per_row` non-zeros per row in random columns, values
// uniform in [-1,1].  If m == n and shift != 0, `shift` is added on the diagonal (which is then
// always present), making the matrix nonsingular for shift large enough.
inline SparseMatrix random_sparse(std::size_t m, std::size_t n, std::size_t per_row, unsigned seed,
                                  double shift = 0.0) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::uniform_int_distribution<std::size_t> J(0, n - 1);
    std::vector<std::tuple<std::size_t, std::size_t, double>> t;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t q = 0; q < per_row; ++q) t.emplace_back(i, J(gen), U(gen));
        if (m == n && shift != 0.0) t.emplace_back(i, i, shift);
    }
    return SparseMatrix::from_triplets(m, n, std::move(t));
}

// Multiply column j of A by scale[j] (used to make least-squares problems ill-conditioned with a
// known structure: geometric column scaling gives cond(A) of the order of max/min scale).
inline void scale_columns(SparseMatrix& A, const Vector& scale) {
    for (std::size_t q = 0; q < A.nnz(); ++q) A.val[q] *= scale[A.col[q]];
}

}  // namespace problems
}  // namespace absla
