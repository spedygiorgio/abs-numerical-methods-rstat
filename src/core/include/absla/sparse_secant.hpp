// sparse_secant.hpp - quasi-Newton updates that keep SPARSITY and SYMMETRY, and a minimiser that uses them.
//
// THE PROBLEM
//   Quasi-Newton methods replace a matrix of derivatives by an approximation B, corrected after each step d so that it
//   agrees with the change y of the function along the step:
//             B d = y                                      (secant, or quasi-Newton, equation)
//   Broyden's and the BFGS formulas fill the matrix.  In large problems most elements are known to be zero, and a Hessian is
//   symmetric: we look for the matrices B that satisfy the secant equation AND have these elements in their place.
//
// SOURCE
//   [SZ93] E. Spedicato, J. Zhao, "Explicit general solution of the Quasi-Newton equation with sparsity and symmetry",
//          Optim. Methods Softw. 2 (1993) 311-319.  The paper writes d^T B = y^T and works on the columns of B; here
//          matrices are stored by rows, so its columns are our rows.
//
// THE FORMULA
//   Row i of B has some elements prescribed (zero, or any other value) and the others free.  The conditions on the row are the
//   equations "element = prescribed value", one each, and d^T b_i = y_i.  The Huang algorithm (ABS class) solves them in this order.
//   The first ones only put the prescribed values in place.  Let t be the row so obtained, starting from any row, and d* the
//   vector d with zeros in the prescribed positions.  The last step gives
//             b_i = t + d* (y_i - d^T t) / (d*^T d*)                                        (15)
//   and, starting from all possible rows, one obtains ALL the solutions.  In the paper the starting row is written t + q*, with
//   q* arbitrary in the free positions.  Here q* is not an argument: add it to the matrix given.
//   No linear system has to be solved, and the rows are independent: this is secant_update().  It is Schubert's formula (1970) when
//   the starting matrix is the previous B.
//
//   SYMMETRY.  The rows are computed in some order; when row i comes, its elements in the columns already treated are
//   prescribed: they must be equal to those computed before.  This is symmetric_secant_update().
//
// THREE POINTS OF THE PAPER THAT DO NOT HOLD AS WRITTEN
//   1. Theorem 1 says that the equations of a row are always compatible, also when d* = 0.  They are not: then
//      d^T b_i depends on prescribed elements only.  Example: d = (0,1), b_1 = (free, 0) and y_1 = 1.  (The proof takes a component
//      of d - d* outside the prescribed positions, but there d - d* is zero.)
//   2. With symmetry, the ORDER matters.  In the natural order the method can fail although a solution exists: for the full
//      2 x 2 matrix, d = (1,0) and y = (1,1), row 1 leaves b_12 as it was and row 2 needs b_12 = 1.
//      Remedy (ours): treat the rows by increasing |d_i|.  A row with d_i = 0 then has all the useful elements still free, and a
//      row with d_i != 0 has its diagonal element.  So, if the diagonal is free, the method finds a solution WHENEVER ONE EXISTS,
//      that is unless y_i != 0 for a row where d is zero in all the free positions, and the elements prescribed do not give y_i.
//      It also divides by the largest numbers available.
//   3. The factor of d* is printed as zero when q* = 0, formula (17): it must be zero when d* = 0.
//
// THE LEAST CHANGE
//   (15) changes each row as little as possible, given the previous ones.  The symmetric matrix that changes least as a whole
//   (Frobenius norm) is that of Marwil (1978) and Toint (1977): least_change_secant_update().  It needs the solution of a sparse
//   positive semidefinite system in n unknowns, the multipliers lambda:
//             E_ij = lambda_i d_j + lambda_j d_i   in the free positions,     E d = y - B d .
//   Which one is better in practice?  The paper leaves the question open; see docs/SPARSE_SECANT.md for the experiment.
//
// POSITIVE DEFINITENESS
//   Section 4 of the paper: element b_ii can be prescribed too, and chosen large enough to make the leading submatrix up to i positive
//   definite.  The last row has no freedom left, hence "quasi" positive definite: all but one of the leading submatrices.
//   (All the eigenvalues but one are then positive, by interlacing; the paper says all but two.)  Option quasi_definite.
//   For this the rows must be ordered so that each one still has a free element, with d_j != 0, in a later column.
//   CAUTION: a diagonal element enlarged at one row enlarges the free elements of that row, these the threshold of the next, and
//   so on: in our trials the largest element grew exponentially with n (10^32 for n = 40, tridiagonal, in the worst case).
//
//   A way to obtain the whole matrix positive definite, when it is possible (our construction, after Toint, Math. Prog. 21 (1981) 172-181).
//   For each free pair (i,j) the matrix
//             E_ij = (d_j e_i - d_i e_j)(d_j e_i - d_i e_j)^T
//   respects the pattern, is positive semidefinite and E_ij d = 0: adding it changes nothing in the secant equation.  The
//   sum of all of them, S, is zero only along d (if the pattern is connected and no d_i is zero), and there d^T B d = d^T y.  So
//   B + s S is positive definite for s large enough if d^T y > 0: make_definite().  In the same trials nothing grew.
//
// THE MINIMISER            minimize_sparse()
//   min f(x) without constraints, for large n, when the zeros of the Hessian are known.  Each step minimises the quadratic model
//   g^T s + s^T B s / 2 inside a sphere, by conjugate gradients stopped at the border or where the curvature is negative
//   (Steihaug 1983): so B needs not be positive definite, and only products with B are computed.  B comes from one of the updates
//   above or, for comparison, from differences of gradients: with the pattern known a few of them give the whole
//   Hessian (Curtis, Powell and Reid 1974), for example 3 for a tridiagonal one, whatever n is.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sparse.hpp"

namespace absla {

enum class SecantOrder {
    Increasing,  // by increasing |d_i|: finds a solution whenever there is one, if the diagonal is free
    Given,       // rows 1, 2, ..., n, as in the paper
    Tree         // each row before a neighbour with d_j != 0, as far as possible: the choice for quasi_definite
};

struct SecantOptions {
    // One element per stored entry: not 0 = the value in the matrix given is prescribed.  Empty = all the entries are free.
    // The elements that are not stored are zero and stay zero.
    std::vector<char> fixed;
    SecantOrder order = SecantOrder::Increasing;
    double zero_tol = 1e-14;      // |d_j| <= zero_tol max|d| counts as zero
    double res_tol = 1e-8;        // a row without free elements: b_i^T d = y_i is accepted within res_tol times the terms
    bool quasi_definite = false;  // symmetric_secant_update only: section 4 of the paper
    double min_pivot = 0.1;       // smallest pivot accepted with quasi_definite, relative to the size of the row
};

struct SecantResult {
    SparseMatrix B;                         // same pattern as the matrix given
    bool compatible = true;                 // false: the rows failed_rows do not satisfy the secant equation
    std::vector<std::size_t> failed_rows;
    std::vector<std::size_t> indefinite_rows;  // quasi_definite: without these rows and columns B is positive definite
};

namespace detail {

inline void check_secant(const SparseMatrix& B, const Vector& d, const Vector& y, const SecantOptions& opt, const char* who) {
    if (d.size() != B.cols || y.size() != B.rows || (!opt.fixed.empty() && opt.fixed.size() != B.nnz()))
        throw std::invalid_argument(std::string("absla::") + who + ": sizes do not match");
}

// d with the negligible elements set to zero.
inline Vector clean_step(Vector d, double zero_tol) {
    double largest = 0;
    for (double t : d) largest = std::max(largest, std::fabs(t));
    for (double& t : d)
        if (std::fabs(t) <= zero_tol * largest) t = 0;
    return d;
}

// The same, and both sides of B d = y times a power of 2 that brings d close to norm 1: nothing changes, but the products do not
// overflow.
inline void normalise_step(Vector& d, Vector& y, double zero_tol) {
    d = clean_step(std::move(d), zero_tol);
    const double f = scale_to_one(norm(d));
    for (double& t : d) t *= f;
    for (double& t : y) t *= f;
}

// Formula (15) on row i.  free(q) says whether entry q may change.  Returns false if the equation is not satisfied.
template <class Free>
bool secant_row(SparseMatrix& B, std::size_t i, const Vector& d, const Vector& y, double res_tol, Free&& free) {
    double r = y[i], size = std::fabs(y[i]), dd = 0;
    for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
        const double t = B.val[q] * d[B.col[q]];
        r -= t;
        size += std::fabs(t);
        if (free(q)) dd = std::max(dd, std::fabs(d[B.col[q]]));
    }
    if (dd == 0) return std::fabs(r) <= res_tol * size;
    // Divided by the largest element, so that the squares neither overflow nor vanish.
    const double largest = dd;
    dd = 0;
    for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
        if (free(q)) dd += (d[B.col[q]] / largest) * (d[B.col[q]] / largest);
    for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
        if (free(q)) B.val[q] += (r / largest) * ((d[B.col[q]] / largest) / dd);
    return true;
}

// Position of the entry (j,i) for each stored entry (i,j).  Throws if the pattern is not symmetric.
inline std::vector<std::size_t> transposed_entries(const SparseMatrix& B) {
    if (B.rows != B.cols) throw std::invalid_argument("absla: the matrix is not square");
    std::vector<std::size_t> next(B.row_ptr.begin(), B.row_ptr.end() - 1), back(B.nnz());
    // Column by column of the transpose: the entries (i,j), taken by rows, meet those of row j in order.
    for (std::size_t i = 0; i < B.rows; ++i)
        for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
            const std::size_t j = B.col[q], p = next[j]++;
            if (p >= B.row_ptr[j + 1] || B.col[p] != i) throw std::invalid_argument("absla: the pattern is not symmetric");
            back[q] = p;
        }
    return back;
}

}  // namespace detail

// ---- 1. without symmetry -----------------------------------------------------------------------------------------------

// The matrix with the pattern of J (m x n) that satisfies J d = y and changes the free elements as little as possible.
inline SecantResult secant_update(SparseMatrix J, Vector d, Vector y, const SecantOptions& opt = {}) {
    detail::check_secant(J, d, y, opt, "secant_update");
    detail::normalise_step(d, y, opt.zero_tol);
    SecantResult r;
    for (std::size_t i = 0; i < J.rows; ++i)
        if (!detail::secant_row(J, i, d, y, opt.res_tol, [&](std::size_t q) { return opt.fixed.empty() || !opt.fixed[q]; }))
            r.failed_rows.push_back(i);
    r.compatible = r.failed_rows.empty();
    r.B = std::move(J);
    return r;
}

// ---- 2. with symmetry, explicit ------------------------------------------------------------------------------------------

namespace detail {

// The rows in the order SecantOrder asks for.
inline std::vector<std::size_t> secant_order(const SparseMatrix& B, const Vector& d, const SecantOptions& opt) {
    const std::size_t n = B.rows;
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    if (opt.order == SecantOrder::Given) return order;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return std::fabs(d[a]) < std::fabs(d[b]); });
    if (opt.order == SecantOrder::Increasing) return order;
    // Tree: the rows with d_i = 0 first; the others from the leaves to the roots of trees that span the connected parts of the
    // pattern.  Built backwards, starting from the largest |d_i| of each part.
    std::vector<std::size_t> backwards;
    std::vector<char> seen(n, 0);
    for (std::size_t k = n; k-- > 0;) {
        if (seen[order[k]] || d[order[k]] == 0) continue;
        seen[order[k]] = 1;
        backwards.push_back(order[k]);
        for (std::size_t h = backwards.size() - 1; h < backwards.size(); ++h) {
            const std::size_t i = backwards[h];
            for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
                const std::size_t j = B.col[q];
                if (seen[j] || d[j] == 0 || (!opt.fixed.empty() && opt.fixed[q])) continue;
                seen[j] = 1;
                backwards.push_back(j);
            }
        }
    }
    for (std::size_t k = n; k-- > 0;)
        if (d[order[k]] == 0) backwards.push_back(order[k]);
    return {backwards.rbegin(), backwards.rend()};
}

}  // namespace detail

// Sparse Cholesky factorization built one row at a time, in the order in which the rows are given.
class GrowingCholesky {
public:
    explicit GrowingCholesky(std::size_t n) : column_(n), diagonal_(n, 0.0), position_(n, none), w_(n, 0.0), marked_(n, 0) {}
    // First half of a step: the part of row i of B already known (columns j already accepted) is solved against L.
    // Returns the smallest value b_ii must exceed, b*^T (B*)^{-1} b* in the paper.
    double start(const SparseMatrix& B, std::size_t i) {
        row_ = i;
        pattern_.clear();
        std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<std::size_t>> todo;
        for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
            const std::size_t j = B.col[q];
            if (position_[j] == none) continue;
            if (!marked_[position_[j]]) marked_[position_[j]] = 1, todo.push(position_[j]);
            w_[position_[j]] = B.val[q];
        }
        double threshold = 0;
        while (!todo.empty()) {
            const std::size_t k = todo.top();
            todo.pop();
            pattern_.push_back(k);
            const double t = w_[k] /= diagonal_[k];
            threshold += t * t;
            for (const auto& [r, v] : column_[k]) {      // r: a row accepted later
                const std::size_t p = position_[r];
                if (!marked_[p]) marked_[p] = 1, todo.push(p);
                w_[p] -= v * t;
            }
        }
        return threshold;
    }
    // Second half: accept the row with this pivot (b_ii minus the threshold), or give it up.
    void accept(double pivot) {
        const std::size_t p = order_.size();
        for (std::size_t k : pattern_) {
            if (w_[k] != 0) column_[k].emplace_back(row_, w_[k]);
        }
        clear();
        diagonal_[p] = std::sqrt(pivot);
        position_[row_] = p;
        order_.push_back(row_);
    }
    void clear() {
        for (std::size_t k : pattern_) w_[k] = 0, marked_[k] = 0;
        pattern_.clear();
    }
    // Solves B x = b once all the rows have been accepted.
    Vector solve(const Vector& b) const {
        const std::size_t n = order_.size();
        Vector z(n), x(n);
        for (std::size_t k = 0; k < n; ++k) z[k] = b[order_[k]];
        for (std::size_t k = 0; k < n; ++k) {
            z[k] /= diagonal_[k];
            for (const auto& [r, v] : column_[k]) z[position_[r]] -= v * z[k];
        }
        for (std::size_t k = n; k-- > 0;) {
            for (const auto& [r, v] : column_[k]) z[k] -= v * z[position_[r]];
            z[k] /= diagonal_[k];
        }
        for (std::size_t k = 0; k < n; ++k) x[order_[k]] = z[k];
        return x;
    }

private:
    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    std::vector<std::vector<std::pair<std::size_t, double>>> column_;   // by position: (row, value) below the diagonal
    std::vector<double> diagonal_;
    std::vector<std::size_t> order_, position_;                         // position -> row, row -> position
    Vector w_;                                                          // work space, by position
    std::vector<char> marked_;
    std::vector<std::size_t> pattern_;
    std::size_t row_ = 0;
};

// Is the symmetric matrix B positive definite?  tol: smallest pivot accepted, relative to the diagonal element.
inline bool is_positive_definite(const SparseMatrix& B, double tol = 1e-12) {
    if (B.rows != B.cols) throw std::invalid_argument("absla::is_positive_definite: the matrix is not square");
    GrowingCholesky L(B.rows);
    for (std::size_t i = 0; i < B.rows; ++i) {
        double diagonal = 0;
        for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
            if (B.col[q] == i) diagonal = B.val[q];
        const double pivot = diagonal - L.start(B, i);
        if (!(pivot > tol * diagonal)) return false;
        L.accept(pivot);
    }
    return true;
}

// A symmetric matrix with the pattern of B (symmetric, like its prescribed entries) that satisfies B d = y, by formula (15) on
// one row after the other.  Cost: a few operations per stored element, plus the ordering.
inline SecantResult symmetric_secant_update(SparseMatrix B, Vector d, Vector y, const SecantOptions& opt = {}) {
    detail::check_secant(B, d, y, opt, "symmetric_secant_update");
    const std::vector<std::size_t> back = detail::transposed_entries(B);
    detail::normalise_step(d, y, opt.zero_tol);
    const std::vector<std::size_t> order = detail::secant_order(B, d, opt);
    std::vector<char> done(B.rows, 0);
    SecantResult r;
    GrowingCholesky L(opt.quasi_definite ? B.rows : 0);
    Vector before;
    for (std::size_t i : order) {
        const std::size_t first = B.row_ptr[i], last = B.row_ptr[i + 1];
        std::size_t diagonal = last;
        for (std::size_t q = first; q < last; ++q)
            if (B.col[q] == i) diagonal = q;
        const auto free = [&](std::size_t q) { return !done[B.col[q]] && (opt.fixed.empty() || !opt.fixed[q]); };
        if (opt.quasi_definite) before.assign(B.val.begin() + std::ptrdiff_t(first), B.val.begin() + std::ptrdiff_t(last));
        bool ok = detail::secant_row(B, i, d, y, opt.res_tol, free);
        if (opt.quasi_definite) {
            const double threshold = L.start(B, i);
            double size = threshold;
            for (double v : before) size = std::max(size, std::fabs(v));
            if (size == 0) size = 1;
            const double least = threshold + opt.min_pivot * size;
            double value = diagonal < last ? B.val[diagonal] : 0;
            if (!(value >= least) && diagonal < last && free(diagonal)) {
                // Prescribe b_ii too, equation (20), and satisfy the secant equation with the elements that remain.
                const Vector computed(B.val.begin() + std::ptrdiff_t(first), B.val.begin() + std::ptrdiff_t(last));
                std::copy(before.begin(), before.end(), B.val.begin() + std::ptrdiff_t(first));
                B.val[diagonal] = least;
                const bool again = detail::secant_row(B, i, d, y, opt.res_tol, [&](std::size_t q) { return q != diagonal && free(q); });
                if (again || !ok) {
                    value = least;
                    ok = again;
                } else {
                    std::copy(computed.begin(), computed.end(), B.val.begin() + std::ptrdiff_t(first));
                }
            }
            if (value > threshold) {
                L.accept(value - threshold);
            } else {
                L.clear();
                r.indefinite_rows.push_back(i);
            }
        }
        if (!ok) r.failed_rows.push_back(i);
        for (std::size_t q = first; q < last; ++q)
            if (free(q)) B.val[back[q]] = B.val[q];
        done[i] = 1;
    }
    r.compatible = r.failed_rows.empty();
    r.B = std::move(B);
    return r;
}

// ---- 3. with symmetry, least change ----------------------------------------------------------------------------------------

// The symmetric matrix with the pattern of B that satisfies B d = y and is the nearest to B in the Frobenius norm.  The system of
// the multipliers is solved by conjugate gradients; what remains of the residual is removed by the explicit method.
inline SecantResult least_change_secant_update(SparseMatrix B, Vector d, Vector y, const SecantOptions& opt = {}) {
    detail::check_secant(B, d, y, opt, "least_change_secant_update");
    detail::transposed_entries(B);
    detail::normalise_step(d, y, opt.zero_tol);
    const std::size_t n = B.rows;
    double scale = 0;
    for (double t : d) scale = std::max(scale, std::fabs(t));
    if (scale > 0) {
        Vector e(d);                                           // the step with largest element 1
        for (double& t : e) t /= scale;
        const auto free = [&](std::size_t q) { return opt.fixed.empty() || !opt.fixed[q]; };
        // (Q v)_i = v_i sum e_j^2 + e_i sum e_j v_j, the sums on the free elements of row i.
        Vector sum(n, 0.0), diagonal(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
                if (!free(q)) continue;
                const double t = e[B.col[q]];
                sum[i] += t * t;
                if (B.col[q] == i) diagonal[i] = t * t;
            }
            diagonal[i] += sum[i];
        }
        const auto multiply = [&](const Vector& v) {
            Vector w(n);
            for (std::size_t i = 0; i < n; ++i) {
                double s = 0;
                if (e[i] != 0)
                    for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
                        if (free(q)) s += e[B.col[q]] * v[B.col[q]];
                w[i] = v[i] * sum[i] + e[i] * s;
            }
            return w;
        };
        Vector r = matvec(B, e), lambda(n, 0.0), z(n), p;
        for (std::size_t i = 0; i < n; ++i) r[i] = diagonal[i] > 0 ? y[i] / scale - r[i] : 0.0;
        const auto precondition = [&] {
            for (std::size_t i = 0; i < n; ++i) z[i] = diagonal[i] > 0 ? r[i] / diagonal[i] : 0.0;
        };
        precondition();
        p = z;
        double rz = dot(r, z);
        const double stop = 1e-20 * rz;                        // squared: 1e-10 on the residual
        for (std::size_t it = 0; it < 4 * n + 20 && rz > stop; ++it) {
            const Vector w = multiply(p);
            const double pw = dot(p, w);
            if (!(pw > 0)) break;
            const double a = rz / pw;
            for (std::size_t i = 0; i < n; ++i) lambda[i] += a * p[i], r[i] -= a * w[i];
            precondition();
            const double next = dot(r, z);
            for (std::size_t i = 0; i < n; ++i) p[i] = z[i] + (next / rz) * p[i];
            rz = next;
        }
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
                if (free(q)) B.val[q] += lambda[i] * e[B.col[q]] + lambda[B.col[q]] * e[i];
    }
    SecantOptions rest = opt;
    rest.quasi_definite = false;
    rest.order = SecantOrder::Increasing;
    return symmetric_secant_update(std::move(B), std::move(d), std::move(y), rest);
}

// ---- 4. positive definiteness ------------------------------------------------------------------------------------------------

// Adds to a symmetric B with B d = y a matrix S with S d = 0 and the same pattern, large enough to make it positive definite.
// Returns false (B is then the last matrix tried) if no size up to max_tries was enough: certainly so when d^T y <= 0.
inline bool make_definite(SparseMatrix& B, const Vector& step, const SecantOptions& opt = {}, int max_tries = 20) {
    if (step.size() != B.rows) throw std::invalid_argument("absla::make_definite: sizes do not match");
    detail::transposed_entries(B);
    if (is_positive_definite(B)) return true;
    const Vector d = detail::clean_step(step, opt.zero_tol);
    const std::size_t n = B.rows;
    std::vector<std::size_t> diagonal(n, B.nnz());
    double size = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
            if (B.col[q] == i && (opt.fixed.empty() || !opt.fixed[q])) diagonal[i] = q;
            size = std::max(size, std::fabs(B.val[q]));
        }
    if (size == 0) size = 1;
    // S = sum of E_ij / (d_i^2 + d_j^2): its elements are at most 1 for each pair.
    double s = 0.01 * size;
    for (int k = 0; k < max_tries; ++k, s *= 2) {              // the sums of s give 0.01, 0.03, 0.07 ... times size
        for (std::size_t i = 0; i < n; ++i) {
            if (diagonal[i] == B.nnz()) continue;
            if (d[i] == 0) B.val[diagonal[i]] += s;            // the element b_ii does not appear in the secant equation
            for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) {
                const std::size_t j = B.col[q];
                if (j == i || (!opt.fixed.empty() && opt.fixed[q]) || diagonal[j] == B.nnz() || d[i] == 0 || d[j] == 0) continue;
                const double h = std::hypot(d[i], d[j]), a = d[i] / h, b = d[j] / h;
                B.val[diagonal[i]] += s * b * b;
                B.val[q] -= s * a * b;
            }
        }
        if (is_positive_definite(B)) return true;
    }
    return false;
}

// ---- 5. minimisation of a function with a sparse Hessian ----------------------------------------------------------------------

enum class SparseHessian {
    Differences,   // B computed again at each iteration from differences of gradients
    LeastChange,   // least_change_secant_update
    Explicit,      // symmetric_secant_update, rows by increasing |d_i|
    ExplicitGiven  // symmetric_secant_update, rows in their natural order, as in the paper
};

struct SparseMinimizeOptions {
    SparseHessian hessian = SparseHessian::Explicit;
    bool start_from_differences = true;   // updates only: the first B from differences; otherwise a multiple of I
    double tol = 1e-7;                    // converged when max |g_i| <= tol max(1, max |g_i| at the start)
    int max_iter = 1000;
    double radius = 0;                    // first radius; 0 = chosen from the first gradient
    SecantOptions secant;                 // tolerances of the updates (fixed must be empty)
};

enum class SparseMinimizeStatus { Converged, IterationLimit, NoProgress, Undefined /* f or g not finite at x0 */ };

struct SparseMinimizeResult {
    SparseMinimizeStatus status = SparseMinimizeStatus::IterationLimit;
    Vector x, g;
    double f = 0;
    SparseMatrix B;                       // the last approximation of the Hessian
    int iterations = 0;                   // steps computed
    long long evaluations = 0;            // calls of f with its gradient
    long long products = 0;               // products of B with a vector
    int groups = 0;                       // gradients needed for one Hessian by differences
};

// Groups of columns without common rows: the columns of a group can share one difference (greedy).  group[j] is the number of
// the group of column j.
inline std::vector<std::size_t> column_groups(const SparseMatrix& B, std::size_t& count) {
    std::vector<std::vector<std::size_t>> rows(B.cols);
    for (std::size_t i = 0; i < B.rows; ++i)
        for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q) rows[B.col[q]].push_back(i);
    constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> group(B.cols, none), used(B.cols + 1, none);
    count = 0;
    for (std::size_t j = 0; j < B.cols; ++j) {
        for (std::size_t i : rows[j])
            for (std::size_t q = B.row_ptr[i]; q < B.row_ptr[i + 1]; ++q)
                if (group[B.col[q]] != none) used[group[B.col[q]]] = j;
        std::size_t k = 0;
        while (used[k] == j) ++k;
        group[j] = k;
        count = std::max(count, k + 1);
    }
    return group;
}

// f(x, g) returns the value and writes the gradient.  `pattern`: the elements of the Hessian that can be different from zero, on
// both sides of the diagonal, which must be there too; its values are not used.
inline SparseMinimizeResult minimize_sparse(const std::function<double(const Vector&, Vector&)>& f, const SparseMatrix& pattern,
                                            Vector x0, const SparseMinimizeOptions& opt = {}) {
    const std::size_t n = x0.size();
    if (pattern.rows != n || pattern.cols != n) throw std::invalid_argument("absla::minimize_sparse: the pattern must be n x n");
    const std::vector<std::size_t> back = detail::transposed_entries(pattern);
    std::vector<std::size_t> diagonal(n, pattern.nnz());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t q = pattern.row_ptr[i]; q < pattern.row_ptr[i + 1]; ++q)
            if (pattern.col[q] == i) diagonal[i] = q;
    for (std::size_t q : diagonal)
        if (q == pattern.nnz()) throw std::invalid_argument("absla::minimize_sparse: the pattern must contain the diagonal");
    const auto largest = [](const Vector& v) {
        double m = 0;
        for (double t : v) m = std::isfinite(t) ? std::max(m, std::fabs(t)) : std::numeric_limits<double>::infinity();
        return m;
    };

    SparseMinimizeResult r;
    r.x = std::move(x0);
    r.g.assign(n, 0.0);
    r.B = pattern;
    std::fill(r.B.val.begin(), r.B.val.end(), 0.0);
    std::size_t groups = 0;
    const std::vector<std::size_t> group = column_groups(pattern, groups);
    r.groups = static_cast<int>(groups);
    const auto evaluate = [&](const Vector& x, Vector& g) {
        ++r.evaluations;
        const double v = f(x, g);
        return std::isfinite(v) && std::isfinite(largest(g)) ? v : std::numeric_limits<double>::infinity();
    };
    r.f = evaluate(r.x, r.g);
    if (!std::isfinite(r.f)) return r.status = SparseMinimizeStatus::Undefined, r;
    const double goal = opt.tol * std::max(1.0, largest(r.g));

    // One forward difference for each group.  The two values obtained for b_ij and b_ji are averaged.  False: f not defined nearby.
    const auto differences = [&] {
        const Vector old = r.B.val;
        Vector z, gz(n), h(n);
        for (std::size_t j = 0; j < n; ++j) {
            const double t = 1.5e-8 * std::max(std::fabs(r.x[j]), 1.0);
            h[j] = (r.x[j] + t) - r.x[j];
        }
        for (std::size_t k = 0; k < groups; ++k) {
            z = r.x;
            for (std::size_t j = 0; j < n; ++j)
                if (group[j] == k) z[j] += h[j];
            if (!std::isfinite(evaluate(z, gz))) return r.B.val = old, false;
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t q = r.B.row_ptr[i]; q < r.B.row_ptr[i + 1]; ++q)
                    if (group[r.B.col[q]] == k) r.B.val[q] = (gz[i] - r.g[i]) / h[r.B.col[q]];
        }
        for (std::size_t q = 0; q < back.size(); ++q)
            if (q < back[q]) r.B.val[q] = r.B.val[back[q]] = 0.5 * (r.B.val[q] + r.B.val[back[q]]);
        return true;
    };
    const auto identity = [&](double size) {
        std::fill(r.B.val.begin(), r.B.val.end(), 0.0);
        for (std::size_t q : diagonal) r.B.val[q] = size;
    };
    const bool by_differences = opt.hessian == SparseHessian::Differences;
    bool scaled = true;                                       // false: B is still the arbitrary multiple of I
    if (!((by_differences || opt.start_from_differences) && differences())) identity(1.0), scaled = false;

    double radius = opt.radius > 0 ? opt.radius : std::max(1.0, 0.1 * norm(r.x));
    Vector z(n), gz(n), s(n), residual, p, Bp, Bs;
    int shrunk = 0;
    for (;;) {
        if (largest(r.g) <= goal) return r.status = SparseMinimizeStatus::Converged, r;
        if (r.iterations == opt.max_iter) return r.status = SparseMinimizeStatus::IterationLimit, r;
        ++r.iterations;
        // Steihaug: conjugate gradients on B s = -g from s = 0.
        std::fill(s.begin(), s.end(), 0.0);
        Bs = s;
        residual = r.g;
        p = r.g;
        for (double& t : p) t = -t;
        const double g0 = norm(r.g), enough = g0 * std::min(0.1, std::sqrt(g0 / std::max(1.0, norm(r.x))));
        double rr = g0 * g0, ss = 0;
        for (std::size_t it = 0; it < 2 * n + 10 && std::sqrt(rr) > enough; ++it) {
            Bp = matvec(r.B, p);
            ++r.products;
            const double curvature = dot(p, Bp), pp = dot(p, p), sp = dot(s, p);
            double a = rr / curvature;
            const bool out = !(curvature > 0) || ss + 2 * a * sp + a * a * pp >= radius * radius;
            if (out) a = (std::sqrt(std::max(0.0, sp * sp + pp * (radius * radius - ss))) - sp) / pp;
            for (std::size_t i = 0; i < n; ++i) s[i] += a * p[i], Bs[i] += a * Bp[i], residual[i] += a * Bp[i];
            if (out) break;
            ss = dot(s, s);
            const double next = dot(residual, residual);
            for (std::size_t i = 0; i < n; ++i) p[i] = -residual[i] + (next / rr) * p[i];
            rr = next;
        }
        const double predicted = -(dot(r.g, s) + 0.5 * dot(s, Bs)), length = norm(s);
        for (std::size_t i = 0; i < n; ++i) z[i] = r.x[i] + s[i];
        const double fz = evaluate(z, gz);
        // Near the minimum f cannot tell any more whether the step is good: then the gradient decides.
        const double noise = 1e-14 * std::max(std::fabs(r.f), std::fabs(fz));
        double ratio = std::isfinite(fz) ? (r.f - fz) / predicted : -1;
        if (std::isfinite(fz) && predicted <= 10 * noise && std::fabs(r.f - fz) <= 10 * noise) ratio = largest(gz) < largest(r.g) ? 1 : -1;
        const bool good = ratio > 1e-4;
        shrunk = good ? 0 : shrunk + 1;
        if (!(length > 1e-15 * norm(r.x)) || !(predicted > 0) || shrunk > 60) return r.status = SparseMinimizeStatus::NoProgress, r;
        if (ratio < 0.1) radius = 0.25 * length;
        else if (ratio > 0.75 && length > 0.8 * radius) radius *= 2;

        if (!by_differences && std::isfinite(fz)) {
            // The update is made after a bad step too: that is where B is wrong.
            Vector y(n), d(n);
            for (std::size_t i = 0; i < n; ++i) y[i] = gz[i] - r.g[i], d[i] = z[i] - r.x[i];
            if (!scaled && dot(d, y) > 0) identity(dot(y, y) / dot(d, y));
            scaled = true;
            SecantOptions so = opt.secant;
            so.order = opt.hessian == SparseHessian::ExplicitGiven ? SecantOrder::Given : SecantOrder::Increasing;
            SecantResult u = opt.hessian == SparseHessian::LeastChange ? least_change_secant_update(r.B, d, y, so)
                                                                       : symmetric_secant_update(r.B, d, y, so);
            if (std::isfinite(largest(u.B.val))) r.B = std::move(u.B);
        }
        if (good) {
            r.x = z;
            r.g = gz;
            r.f = fz;
            if (by_differences && largest(r.g) > goal) differences();
        }
    }
}

}  // namespace absla
