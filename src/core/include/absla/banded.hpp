// banded.hpp - systems whose matrix has all its nonzeros near the diagonal, by the implicit LX algorithm with a
// MOVING WINDOW: O(n kl ku) operations and O(n ku) memory instead of O(n^2) and more.  Also with some full columns and
// full rows at the end (bordered band: periodic problems, for example), and with the rows given one at a time.
//
// =============================================================================================
// THE PROBLEM
// =============================================================================================
// a_ij = 0 unless  i - kl <= j <= i + ku.  The implicit LX algorithm (implicit_lx.hpp) computes
//        s = H_i a_i ,   k = pivot column ,   p_i = H_i^T e_k ,   x <- x - p_i (a_i^T x - b_i) / s_k ,
//        H_{i+1} = H_i - s p_i^T / s_k .
// Even if A is banded the search directions p_i fill up (they are the columns of U^{-1}): for a tridiagonal matrix
// they have n^2/2 nonzeros.  This is why sparse_lx.hpp is slow on bands.
//
// =============================================================================================
// THE WINDOW
// =============================================================================================
// Call a column USED if it has been a pivot, FREE otherwise.
//   1. Equation i sees the columns i-kl .. i+ku only.  So of the matrix H only these columns matter for s = H a_i and
//      for a_i^T x, and the older ones can be forgotten: no later equation touches them.
//   2. Row r of H, for a column r not yet reached (r > i+ku), is still the row of the identity.  So only the rows of
//      the free columns already reached are needed.  At the start of step i they are  (i+ku) - (i-1) = ku+1 :
//      each equation brings in one column and uses one, WHATEVER the pivots are.
// The part of H to keep has therefore ku+1 rows and kl+ku+1 columns, and its size does not depend on n.
//
// THE SOLUTION is found without the forgotten part.  When k becomes a pivot the general solution of the first i
// equations, in terms of the free columns r, is (row k of  x_{i+1} + H_{i+1}^T q):
//        x_k = y_i - sum_r f_r x_r ,       y_i = -(a_i^T x - b_i) / s_k ,     f_r = s_r / s_k .
// These are at most ku numbers for each equation: they are stored, and at the end the x_k are computed in the reverse order.
//
// The numbers f are the rows of the U of a band LU factorisation with pivots by columns, divided by the pivots.  L is
// never computed, because x is updated together with H.  With pivoting LAPACK's dgbsv needs kl more diagonals for the
// fill-in and stores L; here nothing is added, but another right-hand side needs the whole work again.
//
// Redundant equations are recognised as in the other methods; the free column that they leave stays in the window, which
// grows by one row, until no equation can touch it any more.
//
// solve_tridiagonal() is the same method with kl = ku = 1, written for scalars.
//
// =============================================================================================
// THE BORDER: solve_bordered()
// =============================================================================================
//        [ B  E ]    B banded,  E = the last p columns, full;
//    A = [ C    ]    C = the last q rows, full.
// The last p columns: every equation sees them, so they are in the window from the start and never leave it.  By the count
//   of point 2 the rows of H to keep become ku+1+p.  Abaffy (1991, theorem 3.2 and figure 3.3) has the same count for the
//   implicit LU algorithm without pivots: "the number of vectors needed to be stored is q+p".
// The last q rows need all the columns, also those that the window has forgotten.  So for these rows c the products
//        s_c = H_i c ,     c^T x_i - d
//   are not computed at the end, but updated at each step together with H:
//        H_{i+1} c = H_i c - s (p_i^T c) / s_k ,   where  p_i^T c = (H_i c)_k  is already there.
//   Only the free columns reached matter: q times ku+1+p numbers.  When the turn of these rows comes, s is ready.
// Total: O(n (kl + p + q) (ku + p)) operations.
//
// Why not a band LU of B followed by the small Schur complement of order p, the usual way: that needs B nonsingular and well
// conditioned, which A does not guarantee.  Here B may be singular: a column of the border then becomes the pivot.
//
// =============================================================================================
// ROWS ONE AT A TIME: solve_banded_rows()
// =============================================================================================
// L is never formed and a row is used only once.  So the rows can be produced when needed and never stored.  This matters
// when kl is large: a matrix FULL below the diagonal with ku diagonals above it (kl = n) has n^2/2 nonzeros, but the work
// memory is about 2 n (ku+1) numbers.  Any LU factorisation must keep L, which has n^2/2.  (Abaffy 1991, theorem 3.1: "upper
// q-band matrix"; the operations are of the order of n^2 ku.)
//
// J. Abaffy, ABS algorithms for sparse linear systems, in E. Spedicato (ed.), Computer Algorithms for Solving Linear
// Algebraic Equations, NATO ASI F77, Springer 1991, pp. 111-131.  There: no pivots, no full rows, and x computed from the
// search directions; the pivots, the update of H c and the backward computation of x are ours.
//
// The reports of Bodon on banded systems with ABS methods (1992; CERFACS TR/PA/93/13) are not available to us: this is
// our derivation from the definition of the algorithm, and may differ from theirs.
// =============================================================================================
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "matrix.hpp"

namespace absla {

// A matrix with kl diagonals below the main one and ku above.  Row i is stored in kl+ku+1 consecutive places,
// first the element of column i-kl.  The places outside the matrix are not used.
struct BandMatrix {
    std::size_t rows = 0, cols = 0, kl = 0, ku = 0;
    Vector data;
    BandMatrix() = default;
    BandMatrix(std::size_t m, std::size_t n, std::size_t lower, std::size_t upper)
        : rows(m), cols(n), kl(lower), ku(upper), data(m * (lower + upper + 1), 0.0) {}
    bool inside(std::size_t i, std::size_t j) const { return i < rows && j < cols && j + kl >= i && j <= i + ku; }
    // Only for (i, j) in the band.
    double& operator()(std::size_t i, std::size_t j) { return data[i * (kl + ku + 1) + (j + kl - i)]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * (kl + ku + 1) + (j + kl - i)]; }
    std::size_t first(std::size_t i) const { return i > kl ? i - kl : 0; }           // columns of row i: first ..
    std::size_t last(std::size_t i) const { return std::min(i + ku + 1, cols); }     // .. last - 1
};

inline Vector matvec(const BandMatrix& A, const Vector& x) {
    if (x.size() != A.cols) throw std::invalid_argument("absla::matvec: size of x != cols of A");
    Vector y(A.rows, 0.0);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = A.first(i); j < A.last(i); ++j) y[i] += A(i, j) * x[j];
    return y;
}

struct BandedOptions {
    double dep_tol = 1e-11;      // an equation is dependent if its new part is below dep_tol times its size
    double res_tol = 1e-8;       // a dependent equation is satisfied
};

struct BandedResult {
    Vector x;                                  // one solution; the free unknowns are 0
    std::size_t rank = 0;
    bool compatible = true;
    std::vector<std::size_t> dependent_rows;   // redundant equations (or the contradictory one)
};

// The shape of a bordered band matrix.  The last `border_rows` rows and the last `border_cols` columns are full; the rest is a
// band with kl diagonals below the main one and ku above.
struct BandShape {
    std::size_t rows = 0, cols = 0, kl = 0, ku = 0, border_rows = 0, border_cols = 0;
    std::size_t band_rows() const { return rows - border_rows; }
    std::size_t band_cols() const { return cols - border_cols; }
    // Row i of the band has the columns begin(i) .. end(i) - 1, possibly none.
    std::size_t end(std::size_t i) const { return ku >= band_cols() || i >= band_cols() - ku ? band_cols() : i + ku + 1; }
    std::size_t begin(std::size_t i) const { return std::min(i > kl ? i - kl : 0, end(i)); }
};

namespace detail {

// The method.  band(i)[j - begin(i)] is a_ij in the band, border(i)[e] the element of row i in the full column e;
// they are called once for each i, in this order.  full(t) has the `cols` elements of the full row t: it must remain valid.
template <class Band, class Border, class Full>
BandedResult bordered_band(const BandShape& A, Band&& band, Border&& border, Full&& full, const Vector& b, const BandedOptions& opt) {
    const std::size_t m = A.rows, n = A.cols, mb = A.band_rows(), nb = A.band_cols(), p = A.border_cols, q0 = A.border_rows;
    // kl and ku can be larger than the matrix.
    const std::size_t width = std::max<std::size_t>(1, std::min(nb, std::min(A.kl, nb) + std::min(A.ku, nb) + 1));
    BandedResult res;
    res.x.assign(n, 0.0);

    // The window.  Column j < nb of H is in W[(j % width) * stride ..], the full column nb+e in W[(width + e) * stride ..].
    // The element 0 is x_j (the basic solution so far), the element 1+q belongs to the free column that occupies slot q.
    // In this way x is updated like the rows of H.
    std::size_t slots = std::max<std::size_t>(1, std::min(std::min(A.ku, nb) + 1 + p, n)), stride = slots + 1;
    const std::size_t height = width + p;
    std::vector<double> W(height * stride, 0.0), s(stride), f(stride);
    std::vector<double> D(q0 * stride, 0.0);                  // for the full row t:  c^T x - d,  then H c
    for (std::size_t t = 0; t < q0; ++t) D[t * stride] = -b[mb + t];
    std::vector<std::size_t> vacant;                          // slots without a column
    for (std::size_t q = slots; q-- > 0;) vacant.push_back(q);
    std::vector<std::size_t> column(slots, 0);                // slot -> its column

    // What is needed at the end, for each independent equation: the pivot column and its slot, y, and f (all the slots).
    struct Step { std::size_t column, slot, begin, slots; double y; };
    std::vector<Step> steps;
    std::vector<double> multipliers;
    std::vector<std::pair<std::size_t, std::size_t>> dropped; // (number of steps done, slot): free columns given up
    steps.reserve(std::min(m, n));
    multipliers.reserve(std::min(mb, n) * slots);

    double largest_x = 0;                                     // of the basic solutions, for the test of compatibility
    std::size_t reached = 0, used_end = 0;                    // band columns in the window; 1 + the last used one

    const auto widen = [&](std::vector<double>& M, std::size_t count) {      // one more element for each column (or row of D)
        std::vector<double> wider(count * (stride + 1), 0.0);
        for (std::size_t j = 0; j < count; ++j)
            std::copy_n(M.begin() + std::ptrdiff_t(j * stride), stride, wider.begin() + std::ptrdiff_t(j * (stride + 1)));
        M.swap(wider);
    };
    // Column j enters as a row of the identity.  `begin` is the first band column of the present equation, n when the rows
    // of the band are finished and W is not needed any more.
    const auto enter = [&](std::size_t j, std::size_t begin) {
        const bool window = begin < n || n == 0;
        if (vacant.empty()) {
            // A redundant equation has left one free column too many.  If none can be dropped, one slot more.
            for (std::size_t q = 0; q < slots && vacant.empty(); ++q) {
                bool zero = column[q] < std::min(begin, nb);
                for (std::size_t i = begin; window && zero && i < reached; ++i) zero = W[(i % width) * stride + 1 + q] == 0.0;
                for (std::size_t e = 0; window && zero && e < p; ++e) zero = W[(width + e) * stride + 1 + q] == 0.0;
                for (std::size_t t = 0; zero && t < q0; ++t) zero = D[t * stride + 1 + q] == 0.0;
                if (zero) {                                   // no later equation sees it: it remains free, x = 0
                    vacant.push_back(q);
                    dropped.push_back({steps.size(), q});
                }
            }
            if (vacant.empty()) {
                if (window) widen(W, height);
                widen(D, q0);
                vacant.push_back(slots++);
                ++stride;
                s.resize(stride);
                f.resize(stride);
                column.push_back(0);
            }
        }
        const std::size_t q = vacant.back();
        vacant.pop_back();
        column[q] = j;
        if (window) {
            double* w = W.data() + (j < nb ? j % width : width + (j - nb)) * stride;
            std::fill(w, w + stride, 0.0);
            w[1 + q] = 1.0;
        }
        for (std::size_t t = 0; t < q0; ++t) D[t * stride + 1 + q] = full(t)[j];
    };
    // From s: the largest element is the pivot, whose position in s is returned; or 0, and the equation is dependent.
    const auto choose = [&](std::size_t i, double size) {
        std::size_t at = 0;
        double largest = 0;
        for (std::size_t q = 1; q < stride; ++q)
            if (!(std::fabs(s[q]) <= largest)) largest = std::fabs(s[q]), at = q;
        if (!std::isfinite(largest) || !std::isfinite(s[0]))
            throw std::invalid_argument("absla::solve_banded: NaN, infinity or overflow");
        if (at == 0 || !(largest > opt.dep_tol * size)) {      // at = 0: a zero row, whatever dep_tol is
            res.dependent_rows.push_back(i);
            if (!equation_holds(s[0], std::fabs(b[i]), size, largest_x, opt.res_tol)) res.compatible = false;
            return std::size_t(0);
        }
        for (std::size_t q = 0; q < stride; ++q) f[q] = s[q] / s[at];
        steps.push_back({column[at - 1], at - 1, multipliers.size(), slots, -f[0]});
        multipliers.insert(multipliers.end(), f.begin() + 1, f.end());
        largest_x = std::max(largest_x, std::fabs(f[0]));
        return at;
    };
    // w <- w - w[at] f, for a column of H (with its x) or for a full row (with its residual).
    const auto update = [&](double* w, std::size_t at) {
        const double t = w[at];
        if (t == 0.0) return;                                // a free column, or not touched
        for (std::size_t q = 0; q < stride; ++q) w[q] -= t * f[q];
        w[at] = 0.0;                                         // the slot is vacant now
    };

    for (std::size_t e = 0; e < p; ++e) enter(nb + e, 0);
    for (std::size_t i = 0; i < mb; ++i) {
        const std::size_t begin = A.begin(i), end = A.end(i);
        for (; reached < end; ++reached) enter(reached, begin);
        // ---- s = H a,  and  a^T x - b  in the element 0 --------------------------------------------------------
        const double* a = band(i);
        const double* c = border(i);
        std::fill(s.begin(), s.end(), 0.0);
        s[0] = -b[i];
        double size = 0;
        const std::size_t dense = std::max(begin, std::min(used_end, end));  // from here on no column is used:
        for (std::size_t j = begin; j < end; ++j) size = std::max(size, std::fabs(a[j - begin]));
        for (std::size_t j = begin; j < dense; ++j) {
            const double t = a[j - begin];
            const double* w = W.data() + (j % width) * stride;
            for (std::size_t q = 0; q < stride; ++q) s[q] += t * w[q];
        }
        for (std::size_t q = 0; q < slots; ++q)                              // the columns are those of the identity
            if (column[q] >= dense && column[q] < end) s[1 + q] += a[column[q] - begin];
        for (std::size_t e = 0; e < p; ++e) {
            size = std::max(size, std::fabs(c[e]));
            const double* w = W.data() + (width + e) * stride;
            for (std::size_t q = 0; q < stride; ++q) s[q] += c[e] * w[q];
        }
        // ---- H <- H - s p^T / s_k,  x <- x - p (a^T x - b) / s_k ;   p_j is the element `at` of column j --------------
        const std::size_t at = choose(i, size);
        if (!res.compatible) break;
        if (at == 0) continue;
        const std::size_t k = column[at - 1];
        for (std::size_t j = begin; j < dense; ++j) update(W.data() + (j % width) * stride, at);
        for (std::size_t e = 0; e < p; ++e) update(W.data() + (width + e) * stride, at);
        for (std::size_t t = 0; t < q0; ++t) update(D.data() + t * stride, at);
        if (k < nb) {
            if (k >= begin) {                                // an older column is out of the window, and its place is taken
                double* w = W.data() + (k % width) * stride;
                for (std::size_t q = 0; q < stride; ++q) w[q] = -f[q];
                w[at] = 0.0;
            }
            used_end = std::max(used_end, k + 1);
        }
        vacant.push_back(at - 1);
    }
    // ---- the full rows: s has been kept up to date ---------------------------------------------------------------------
    if (q0 > 0 && res.compatible) {
        for (; reached < nb; ++reached) enter(reached, n);
        for (std::size_t t = 0; t < q0; ++t) {
            double size = 0;
            for (std::size_t j = 0; j < n; ++j) size = std::max(size, std::fabs(full(t)[j]));
            std::copy_n(D.begin() + std::ptrdiff_t(t * stride), stride, s.begin());
            const std::size_t at = choose(mb + t, size);
            if (!res.compatible) break;
            if (at == 0) continue;
            for (std::size_t u = t + 1; u < q0; ++u) update(D.data() + u * stride, at);
            vacant.push_back(at - 1);
            column[at - 1] = n;                              // no column
        }
    }
    res.rank = steps.size();

    // ---- x_k = y - sum f_r x_r, from the last equation to the first ------------------------------------------------
    // value[q]: x of the column that was in slot q at that step.  The columns free at the end have x = 0.
    std::vector<double> value(slots, 0.0);
    for (std::size_t t = steps.size(); t-- > 0;) {
        for (; !dropped.empty() && dropped.back().first > t; dropped.pop_back()) value[dropped.back().second] = 0.0;
        const Step& e = steps[t];
        const double* g = multipliers.data() + e.begin;
        double x = e.y;
        value[e.slot] = 0.0;                                 // its next column, not in this equation
        for (std::size_t q = 0; q < e.slots; ++q) x -= g[q] * value[q];
        res.x[e.column] = value[e.slot] = x;
    }
    return res;
}

inline void check_shape(const BandShape& A, const Vector& b, const char* name) {
    if (b.size() != A.rows) throw std::invalid_argument(std::string("absla::") + name + ": size of b != rows of A");
    if (A.border_rows > A.rows || A.border_cols > A.cols)
        throw std::invalid_argument(std::string("absla::") + name + ": the border is larger than the matrix");
}

}  // namespace detail

// A x = b, A banded of any shape.
inline BandedResult solve_banded(const BandMatrix& A, const Vector& b, BandedOptions opt = {}) {
    const BandShape shape{A.rows, A.cols, A.kl, A.ku, 0, 0};
    detail::check_shape(shape, b, "solve_banded");
    const std::size_t width = A.kl + A.ku + 1;
    const auto none = [](std::size_t) -> const double* { return nullptr; };
    return detail::bordered_band(
        shape, [&](std::size_t i) { return shape.begin(i) < shape.end(i) ? &A.data[i * width] + (shape.begin(i) + A.kl - i) : nullptr; },
        none, none, b, opt);
}

// A bordered band matrix.  `band` has all the rows and columns but the last ones; last_cols is (rows - q) x p, last_rows is
// q x (all the columns), the corner included.
struct BorderedBandMatrix {
    BandMatrix band;
    Matrix last_cols, last_rows;
    BorderedBandMatrix() = default;
    BorderedBandMatrix(std::size_t m, std::size_t n, std::size_t kl, std::size_t ku, std::size_t q, std::size_t p)
        : band(m >= q ? m - q : throw std::invalid_argument("absla::BorderedBandMatrix: more full rows than rows"),
               n >= p ? n - p : throw std::invalid_argument("absla::BorderedBandMatrix: more full columns than columns"), kl, ku),
          last_cols(m - q, p), last_rows(q, n) {}
    std::size_t rows() const { return band.rows + last_rows.rows; }
    std::size_t cols() const { return band.cols + last_cols.cols; }
};

inline Vector matvec(const BorderedBandMatrix& A, const Vector& x) {
    if (x.size() != A.cols()) throw std::invalid_argument("absla::matvec: size of x != cols of A");
    Vector y = matvec(A.band, Vector(x.begin(), x.begin() + std::ptrdiff_t(A.band.cols)));
    y.resize(A.rows(), 0.0);
    for (std::size_t i = 0; i < A.band.rows; ++i)
        for (std::size_t e = 0; e < A.last_cols.cols; ++e) y[i] += A.last_cols(i, e) * x[A.band.cols + e];
    for (std::size_t t = 0; t < A.last_rows.rows; ++t)
        for (std::size_t j = 0; j < x.size(); ++j) y[A.band.rows + t] += A.last_rows(t, j) * x[j];
    return y;
}

// A x = b, A banded with some full rows and columns at the end, of any shape and rank.
inline BandedResult solve_bordered(const BorderedBandMatrix& A, const Vector& b, BandedOptions opt = {}) {
    const BandShape shape{A.rows(), A.cols(), A.band.kl, A.band.ku, A.last_rows.rows, A.last_cols.cols};
    if (A.last_cols.rows != A.band.rows && shape.border_cols > 0)
        throw std::invalid_argument("absla::solve_bordered: rows of last_cols != rows of the band");
    if (A.last_rows.cols != shape.cols && shape.border_rows > 0)
        throw std::invalid_argument("absla::solve_bordered: columns of last_rows != columns of A");
    detail::check_shape(shape, b, "solve_bordered");
    const std::size_t width = A.band.kl + A.band.ku + 1;
    return detail::bordered_band(
        shape,
        [&](std::size_t i) {
            return shape.begin(i) < shape.end(i) ? &A.band.data[i * width] + (shape.begin(i) + A.band.kl - i) : nullptr;
        },
        [&](std::size_t i) { return shape.border_cols > 0 ? A.last_cols.row(i) : nullptr; },
        [&](std::size_t t) { return A.last_rows.row(t); }, b, opt);
}

// The same without storing the matrix.  row(i, a) writes the elements of row i in the array a, of `cols` elements, at the
// place of their column: a[j] = a_ij.  In the places of the band and of the border a is 0 before the call; what is written
// in other places is ignored.  The full rows are asked for first (they are stored), then the others, once each and in order.
// With kl >= cols the matrix is full below the diagonal.
template <class Row>
BandedResult solve_banded_rows(const BandShape& shape, Row&& row, const Vector& b, BandedOptions opt = {}) {
    detail::check_shape(shape, b, "solve_banded_rows");
    const std::size_t n = shape.cols, nb = shape.band_cols();
    Vector last(shape.border_rows * n, 0.0), a(n, 0.0);
    if (n > 0)
        for (std::size_t t = 0; t < shape.border_rows; ++t) row(shape.band_rows() + t, last.data() + t * n);
    return detail::bordered_band(
        shape,
        [&](std::size_t i) -> const double* {
            std::fill(a.begin() + std::ptrdiff_t(shape.begin(i)), a.begin() + std::ptrdiff_t(shape.end(i)), 0.0);
            std::fill(a.begin() + std::ptrdiff_t(nb), a.end(), 0.0);
            if (n > 0) row(i, a.data());
            return a.data() + shape.begin(i);
        },
        [&](std::size_t) -> const double* { return a.data() + nb; }, [&](std::size_t t) -> const double* { return last.data() + t * n; }, b, opt);
}

// A x = b, A square and tridiagonal: lower (n-1 elements), diagonal (n), upper (n-1).
// The window has two free columns: `r`, left by the previous equations, and i+1, just arrived.  Of the row r of H only the
// elements on the columns i-1 and i are needed (h1, h0), and of x the same two (x1, x0).
inline BandedResult solve_tridiagonal(const Vector& lower, const Vector& diagonal, const Vector& upper, const Vector& b,
                                      BandedOptions opt = {}) {
    const std::size_t n = diagonal.size();
    if (b.size() != n || (n > 0 && (lower.size() != n - 1 || upper.size() != n - 1)))
        throw std::invalid_argument("absla::solve_tridiagonal: sizes of the diagonals or of b");
    BandedResult res;
    if (n == 0) return res;
    // Step i:  x_pivot = y - f x_other.  The y are kept in res.x, where the solution takes their place at the end.
    res.x.resize(n);
    Vector multiplier(n);
    std::vector<unsigned char> kept(n);                      // the pivot is i+1, and r remains free
    double h1 = 0, h0 = 1, x1 = 0, x0 = 0;                   // at the first equation r = 0
    std::size_t i = 0;
    for (; i < n; ++i) {
        const double l = i > 0 ? lower[i - 1] : 0.0, d = diagonal[i], u = i + 1 < n ? upper[i] : 0.0;
        const double s = l * h1 + d * h0, v = l * x1 + d * x0 - b[i];
        const double as = std::fabs(s), au = std::fabs(u);
        const double size = std::max(std::max(std::fabs(l), std::fabs(d)), au);
        // A dependent equation (or NaN) is left to the general method.
        if (!(std::max(as, au) > opt.dep_tol * size) || !std::isfinite(as + au + std::fabs(v))) break;
        if (as >= au) {                                      // pivot r; the column i+1 becomes the free one
            const double q = 1.0 / s, f = u * q, y = -v * q;
            res.x[i] = y, multiplier[i] = f;
            x1 = x0 + y * h0, x0 = 0;
            h1 = -f * h0, h0 = 1;
        } else {                                             // pivot i+1; r remains
            const double q = 1.0 / u, f = s * q, y = -v * q;
            res.x[i] = y, multiplier[i] = f;
            kept[i] = 1;
            x1 = x0, x0 = y;
            h1 = h0, h0 = -f;
        }
    }
    if (i < n) {
        BandMatrix A(n, n, 1, 1);
        for (std::size_t j = 0; j < n; ++j) {
            A(j, j) = diagonal[j];
            if (j > 0) A(j, j - 1) = lower[j - 1];
            if (j + 1 < n) A(j, j + 1) = upper[j];
        }
        return solve_banded(A, b, opt);
    }
    res.rank = n;
    // In reverse order.  The pivot of step t is the column t+1 (kept) or r.
    double other = 0;                                        // value of the column that is free after step i
    for (std::size_t t = n; t-- > 0;) {
        const double x = res.x[t] - multiplier[t] * other;    // the pivot
        if (kept[t]) res.x[t + 1] = x;                       // other = x_r, does not change
        else other = x;                                      // it was r, and it is free before step t
        if (t == 0 || !kept[t - 1]) res.x[t] = other;        // column t entered as the free one at step t-1: r = t
    }
    return res;
}

}  // namespace absla
