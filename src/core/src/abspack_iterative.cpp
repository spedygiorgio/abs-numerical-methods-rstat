// abspack_iterative.cpp - the part of the C interface (abspack.h) on sparse matrices, iterative methods and
// nonlinear problems.  As in abspack.cpp, every function checks the arguments, calls the algorithm of the
// header-only core and translates the outcome into a status code.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absla/banded.hpp"
#include "absla/banded_qr.hpp"
#include "absla/feasible_direction.hpp"
#include "absla/kkt_sparse.hpp"
#include "absla/conjugate_type.hpp"
#include "absla/krylov.hpp"
#include "absla/nonlinear.hpp"
#include "absla/nonlinear_least_squares.hpp"
#include "absla/nonlinear_quasi_newton.hpp"
#include "absla/nonlinear_robust.hpp"
#include "absla/sparse.hpp"
#include "absla/sparse_lx.hpp"
#include "absla/sparse_secant.hpp"
#include "abspack.h"
#include "interface.hpp"

using absla::Vector;
using abspack::Int;
using namespace abspack::c_api;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---- sparse matrices --------------------------------------------------------------------------------

// Checks the three arrays and copies them.  row_ptr, col and val are the arguments number `first`, first+1, first+2.
absla::SparseMatrix read_sparse(Int m, Int n, const Int* row_ptr, const Int* col, const double* val, int first) {
    require(row_ptr != nullptr, first, "row_ptr is NULL");
    require(row_ptr[0] == 0, first, "row_ptr must start from 0");
    for (Int i = 0; i < m; ++i) require(row_ptr[i] <= row_ptr[i + 1], first, "row_ptr must not decrease");
    const Int entries = row_ptr[m];
    require(col != nullptr || entries == 0, first + 1, "col is NULL");
    require(val != nullptr || entries == 0, first + 2, "val is NULL");
    for (Int q = 0; q < entries; ++q) {
        require(col[q] >= 0 && col[q] < n, first + 1, "there is no such column");
        require(std::isfinite(val[q]), first + 2, "val contains NaN or infinity");
    }
    bool ordered = true;           // columns strictly increasing inside each row, no zeros
    for (Int i = 0; i < m && ordered; ++i)
        for (Int q = row_ptr[i]; q < row_ptr[i + 1] && ordered; ++q)
            ordered = val[q] != 0.0 && (q == row_ptr[i] || col[q - 1] < col[q]);
    if (!ordered) {
        std::vector<std::tuple<std::size_t, std::size_t, double>> t;
        t.reserve(static_cast<std::size_t>(entries));
        for (Int i = 0; i < m; ++i)
            for (Int q = row_ptr[i]; q < row_ptr[i + 1]; ++q)
                t.emplace_back(static_cast<std::size_t>(i), static_cast<std::size_t>(col[q]), val[q]);
        auto S = absla::SparseMatrix::from_triplets(static_cast<std::size_t>(m), static_cast<std::size_t>(n), std::move(t));
        require(all_finite(S.val), first + 2, "the sum of repeated entries overflows");
        return S;
    }
    absla::SparseMatrix S;
    S.rows = static_cast<std::size_t>(m);
    S.cols = static_cast<std::size_t>(n);
    S.row_ptr.assign(row_ptr, row_ptr + m + 1);
    S.col.assign(col, col + entries);
    S.val.assign(val, val + entries);
    return S;
}

// A pattern, whose stored zeros count.  row_ptr and col are the arguments number `first` and first+1.  In the result the columns
// are in increasing order; from[q] is the place in the arrays of the caller of entry q, or -1 for a diagonal entry added.
absla::SparseMatrix read_pattern(Int m, Int n, const Int* row_ptr, const Int* col, int first, bool add_diagonal, std::vector<Int>& from) {
    require(row_ptr != nullptr, first, "row_ptr is NULL");
    require(row_ptr[0] == 0, first, "row_ptr must start from 0");
    for (Int i = 0; i < m; ++i) require(row_ptr[i] <= row_ptr[i + 1], first, "row_ptr must not decrease");
    require(col != nullptr || row_ptr[m] == 0, first + 1, "col is NULL");
    absla::SparseMatrix S;
    S.rows = static_cast<std::size_t>(m);
    S.cols = static_cast<std::size_t>(n);
    from.clear();
    std::vector<std::pair<Int, Int>> row;          // (column, place)
    for (Int i = 0; i < m; ++i) {
        row.clear();
        bool diagonal = false;
        for (Int q = row_ptr[i]; q < row_ptr[i + 1]; ++q) {
            require(col[q] >= 0 && col[q] < n, first + 1, "there is no such column");
            diagonal = diagonal || col[q] == i;
            row.emplace_back(col[q], q);
        }
        if (add_diagonal && !diagonal) row.emplace_back(i, Int(-1));
        std::sort(row.begin(), row.end());
        for (std::size_t k = 0; k < row.size(); ++k) {
            require(k == 0 || row[k - 1].first < row[k].first, first + 1, "a column is repeated in a row");
            S.col.push_back(static_cast<std::size_t>(row[k].first));
            from.push_back(row[k].second);
        }
        S.row_ptr.push_back(S.col.size());
    }
    S.val.assign(S.col.size(), 0.0);
    return S;
}
// The entry (j,i) of each entry (i,j), as detail::transposed_entries, with a message for the caller.
std::vector<std::size_t> require_symmetric(const absla::SparseMatrix& S, int position) {
    try {
        return absla::detail::transposed_entries(S);
    } catch (const std::invalid_argument&) {
        throw BadArgument{position, "the pattern is not symmetric"};
    }
}

// Does x satisfy all the equations, with the tolerance used for the redundant ones?
bool satisfies(const absla::SparseMatrix& A, const Vector& x, const Vector& b, double res_tol) {
    const double nx = absla::norm(x);
    for (std::size_t i = 0; i < A.rows; ++i)
        if (!absla::detail::equation_holds(A.row_dot(i, x.data()) - b[i], b[i], A.row_norm(i), nx, res_tol)) return false;
    return true;
}

// ---- band matrices ----------------------------------------------------------------------------------

// The arguments 1 to 6 of the two functions on band matrices.
absla::BandShape read_shape(Int m, Int n, Int kl, Int ku, Int border_rows, Int border_cols) {
    require(m >= 0, 1, "m must be >= 0");
    require(n >= 0, 2, "n must be >= 0");
    require(kl >= 0, 3, "kl must be >= 0");
    require(ku >= 0, 4, "ku must be >= 0");
    require(border_rows >= 0 && border_rows <= m, 5, "border_rows must be between 0 and m");
    require(border_cols >= 0 && border_cols <= n, 6, "border_cols must be between 0 and n");
    absla::BandShape shape;
    shape.rows = static_cast<std::size_t>(m), shape.cols = static_cast<std::size_t>(n);
    shape.kl = static_cast<std::size_t>(kl), shape.ku = static_cast<std::size_t>(ku);
    shape.border_rows = static_cast<std::size_t>(border_rows), shape.border_cols = static_cast<std::size_t>(border_cols);
    return shape;
}
// Solves with the rows written by row(i, a), and copies the result.
template <class Row>
void solve_band(const absla::BandShape& shape, Row&& row, const Vector& rhs, double dep_tol, double res_tol, double* x, Int* rank) {
    absla::BandedOptions opt;
    opt.dep_tol = one_by_one_tol(dep_tol);
    opt.res_tol = abspack::default_res_tol(res_tol);
    absla::BandedResult r;
    try {
        r = absla::solve_banded_rows(shape, row, rhs, opt);
    } catch (const std::invalid_argument&) {       // the arguments are right: a number became too large
        std::fill_n(x, shape.cols, kNaN);
        throw Problem{ABSP_NOT_CONVERGED, "NaN, infinity or overflow during the elimination"};
    }
    if (rank) *rank = Int(r.rank);
    if (!r.compatible) {
        std::fill_n(x, shape.cols, kNaN);
        throw Problem{ABSP_INCOMPATIBLE, "the equations are incompatible: row " + std::to_string(r.dependent_rows.back()) +
                                             " (counted from 0) contradicts the previous ones"};
    }
    std::copy(r.x.begin(), r.x.end(), x);
    if (!all_finite(r.x)) throw Problem{ABSP_NOT_CONVERGED, "overflow in the solution"};
}

// The end of the two functions that use banded_qr.hpp: runs `solve` and copies the result.
template <class Solve>
int banded_qr(Solve&& solve, std::size_t n, double* x, double* residual, Int* rank) {
    absla::BandedQrResult r;
    bool good = true;
    try {
        r = solve();
        good = all_finite(r.x);
    } catch (const std::invalid_argument&) {       // the arguments are right: a number became too large
        good = false;
    }
    if (!good) {
        std::fill_n(x, n, kNaN);
        throw Problem{ABSP_NOT_CONVERGED, "overflow during the factorization"};
    }
    if (rank) *rank = Int(r.rank);
    if (residual) *residual = r.residual_norm;
    if (!r.compatible) {
        std::fill_n(x, n, kNaN);
        throw Problem{ABSP_INCOMPATIBLE, absp_status_string(ABSP_INCOMPATIBLE)};
    }
    std::copy(r.x.begin(), r.x.end(), x);
    return ABSP_OK;
}

// ---- iterative methods --------------------------------------------------------------------------------

[[noreturn]] void stopped() { throw Problem{ABSP_STOPPED, absp_status_string(ABSP_STOPPED)}; }

// A matrix known through a function of the caller, in the form wanted by krylov.hpp.
struct CallbackMatrix {
    std::size_t rows, cols;
    absp_dproduct product;
    void* data;

    Vector apply(int transposed, const Vector& x) const {
        Vector y(transposed ? cols : rows, 0.0);
        if (product(transposed, x.data(), y.data(), data) != 0) stopped();
        if (!all_finite(y)) throw Problem{ABSP_NOT_CONVERGED, "a product with the matrix contains NaN or infinity"};
        return y;
    }
};
Vector matvec(const CallbackMatrix& A, const Vector& x) { return A.apply(0, x); }
Vector matTvec(const CallbackMatrix& A, const Vector& x) { return A.apply(1, x); }

// The arguments after the matrix, whose first one is number `first`.
struct KrylovArguments {
    const double* b;
    double tol;
    Int max_iter, restart;
    double* x;
    Int* iterations;
    double *residual, *history;
};

void check_krylov(int method, Int m, Int n, const KrylovArguments& a, int first) {
    require(method >= ABSP_CG && method <= ABSP_BICG, 1, "unknown method");
    require(m >= 1, 2, "m must be >= 1");
    require(n >= 1, 3, "n must be >= 1");
    const bool square = method != ABSP_LSQR && method != ABSP_CRAIG && method != ABSP_ABS_LSQR && method != ABSP_ABS_CRAIG;
    require(!square || m == n, 3, "this method needs a square matrix");
    check_input(a.b, m, 1, m, first, "b is NULL or contains NaN or infinity");
    require(!std::isnan(a.tol), first + 1, "tol is NaN");
    require(a.history == nullptr || a.max_iter > 0, first + 2, "with history, max_iter must be > 0");
    require(a.x != nullptr, first + 4, "x is NULL");
}

template <class Op>
int run_krylov(int method, const Op& A, const KrylovArguments& a) {
    std::fill_n(a.x, A.cols, kNaN);
    if (a.iterations) *a.iterations = 0;
    if (a.residual) *a.residual = kNaN;

    // b is multiplied by a power of 2 that brings it close to norm 1, so that its square cannot overflow.
    Vector b(a.b, a.b + A.rows);
    const double f = absla::detail::scale_to_one(absla::norm(b));
    for (double& t : b) t *= f;

    absla::IterativeOptions opt;
    if (a.tol > 0) opt.tol = a.tol;
    if (a.max_iter > 0) opt.max_iter = static_cast<std::size_t>(a.max_iter);
    if (method == ABSP_CG || method == ABSP_CRAIG || method == ABSP_FRIDMAN) {
        opt.reorthogonalize = a.restart != 0;
        opt.reorth_vectors = a.restart > 0 ? static_cast<std::size_t>(a.restart) : 0;
    } else {
        opt.restart = a.restart > 0 ? static_cast<std::size_t>(a.restart) : 0;
    }
    absla::IterativeResult r;
    switch (method) {
        case ABSP_CG: r = absla::cg(A, b, opt); break;
        case ABSP_GMRES: r = absla::gmres(A, b, opt); break;
        case ABSP_LSQR: r = absla::lsqr(A, b, opt); break;
        case ABSP_CRAIG: r = absla::craig(A, b, opt); break;
        case ABSP_ABS_CG: r = absla::abs_cg(A, b, opt); break;
        case ABSP_ABS_GMRES: r = absla::abs_gmres(A, b, opt); break;
        case ABSP_ABS_LSQR: r = absla::abs_lsqr(A, b, opt); break;
        case ABSP_FRIDMAN: r = absla::fridman(A, b, opt); break;
        case ABSP_BICG: r = absla::bicg(A, b, opt); break;
        default:
            // Its directions are the only ones that lose accuracy with one projection (docs/REPROJECTION.md).
            opt.reproject_kappa = 2.0;
            r = absla::abs_craig(A, b, opt);
            break;
    }

    // The methods update the residual by recursion, and in the end it may be far from the true one.
    const auto ratio = [](double u, double v) { return u == 0.0 ? 0.0 : u / v; };
    Vector e = matvec(A, r.x);
    for (std::size_t i = 0; i < e.size(); ++i) e[i] = b[i] - e[i];
    const double relative = ratio(absla::norm(e), absla::norm(b));
    const bool normal = method == ABSP_LSQR || method == ABSP_ABS_LSQR;
    const double measure = normal ? ratio(absla::norm(matTvec(A, e)), absla::norm(matTvec(A, b))) : relative;
    // LSQR has two tests, and either is enough.  The factor 10 forgives the last digits.
    const double best = normal ? std::min(relative, measure) : measure;
    const bool solved = all_finite(r.x) && (measure <= opt.tol || (r.converged && best <= 10 * opt.tol));

    for (std::size_t j = 0; j < A.cols; ++j) a.x[j] = r.x[j] / f;
    if (a.iterations) *a.iterations = Int(r.iterations);
    if (a.residual) *a.residual = measure;
    if (a.history) std::copy(r.history.begin(), r.history.end(), a.history);
    if (solved) return ABSP_OK;
    if (r.indefinite) throw Problem{ABSP_NOT_POSITIVE_DEFINITE, "the matrix is not positive definite: p'A p <= 0"};
    if (r.converged)
        throw Problem{ABSP_NOT_CONVERGED, "the method believes that it has converged, but because of rounding errors "
                                          "the true residual is larger than tol"};
    throw Problem{ABSP_NOT_CONVERGED, r.message.empty() ? "max_iter reached before the tolerance" : r.message};
}

// ---- nonlinear equations --------------------------------------------------------------------------------

// The equations of the caller.  If they are computed all together, the values at the latest points are kept:
// the core asks for one component at a time, and goes through the same n + 1 points for every row when the
// Jacobian is computed by differences at a fixed point.
class Equations {
public:
    Equations(Int n, bool whole, absp_dequations f, absp_dequations jacobian, void* data)
        : n_(static_cast<std::size_t>(n)), whole_(whole), f_(f), jacobian_(jacobian), data_(data) {}

    double value(std::size_t i, const Vector& x) {
        if (!whole_) {
            double v = kNaN;
            ++evaluations_;
            if (f_(Int(i), x.data(), &v, data_) != 0) stopped();
            return v;
        }
        const std::uint64_t key = hash(x);
        for (const Point& p : points_)
            if (p.key == key && same(p.x, x)) return p.F[i];
        const std::size_t place = points_.size() < n_ + 2 ? points_.size() : oldest_++ % points_.size();
        if (place == points_.size()) points_.emplace_back();
        Point& p = points_[place];
        p.key = key;
        p.x = x;
        p.F.assign(n_, kNaN);
        ++evaluations_;
        if (f_(-1, x.data(), p.F.data(), data_) != 0) stopped();
        return p.F[i];
    }
    void gradient(std::size_t i, const Vector& x, double* g) {
        if (!whole_) {
            if (jacobian_(Int(i), x.data(), g, data_) != 0) stopped();
            return;
        }
        if (J_.empty() || !same(J_point_, x)) {
            J_.assign(n_ * n_, kNaN);
            J_point_ = x;
            if (jacobian_(-1, x.data(), J_.data(), data_) != 0) stopped();
        }
        for (std::size_t j = 0; j < n_; ++j) g[j] = J_[i + j * n_];
    }
    Int evaluations() const { return evaluations_; }

private:
    struct Point {
        std::uint64_t key = 0;
        Vector x, F;
    };
    static bool same(const Vector& a, const Vector& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
    }
    static std::uint64_t hash(const Vector& x) {
        std::uint64_t h = 14695981039346656037ull;
        for (double t : x) {
            std::uint64_t bits;
            std::memcpy(&bits, &t, sizeof bits);
            h = (h ^ bits) * 1099511628211ull;
            h ^= h >> 32;
        }
        return h;
    }
    std::size_t n_;
    bool whole_;
    absp_dequations f_, jacobian_;
    void* data_;
    Int evaluations_ = 0;
    std::vector<Point> points_;
    std::size_t oldest_ = 0;
    Vector J_, J_point_;
};

int limited(Int value, int by_default) { return value > 0 ? int(std::min<Int>(value, 1000000000)) : by_default; }

const char* why(absla::NonlinearStop s) {
    switch (s) {
        case absla::NonlinearStop::SmallStep: return "the steps became too small before reaching the tolerance";
        case absla::NonlinearStop::NoProgress: return "the residual does not decrease any more";
        case absla::NonlinearStop::MaxIterations: return "max_iter reached before the tolerance";
        case absla::NonlinearStop::LocalMinimum: return "x is a local minimum of ||F||, not a solution: try another x0";
        default: return "singular Jacobian, or values that are not finite";
    }
}

}  // namespace

extern "C" {

int absp_dsparse_solve(absp_int m, absp_int n, const absp_int* row_ptr, const absp_int* col, const double* val,
                       const double* b, int pivoting, double dep_tol, double res_tol, double* x, absp_int* rank,
                       absp_int* entries) {
    return guarded([&]() -> int {
        require(m >= 0, 1, "m must be >= 0");
        require(n >= 0, 2, "n must be >= 0");
        const absla::SparseMatrix A = read_sparse(m, n, row_ptr, col, val, 3);
        check_input(b, m, 1, m, 6, "b is NULL or contains NaN or infinity");
        require(pivoting == ABSP_PIVOT_SPARSE || pivoting == ABSP_PIVOT_LARGEST, 7, "unknown pivoting");
        require(!std::isnan(dep_tol), 8, "dep_tol is NaN");
        require(!std::isnan(res_tol), 9, "res_tol is NaN");
        check_output(x, n, 1, 10, "x is NULL");

        const Vector rhs(b, b + m);
        absla::SparseLxOptions opt;
        opt.dep_tol = one_by_one_tol(dep_tol);
        opt.res_tol = abspack::default_res_tol(res_tol);
        opt.pivoting = pivoting == ABSP_PIVOT_LARGEST ? absla::SparsePivoting::Largest : absla::SparsePivoting::Markowitz;
        absla::SparseLxResult r = absla::solve_sparse_lx(A, rhs, opt);
        std::size_t stored = r.nnz_C_peak;
        bool good = r.compatible && satisfies(A, r.x, rhs, opt.res_tol);
        // Also a contradiction may be the effect of large rounding errors: it must be confirmed.
        if (!good && pivoting == ABSP_PIVOT_SPARSE) {
            opt.pivoting = absla::SparsePivoting::Largest;
            r = absla::solve_sparse_lx(A, rhs, opt);
            stored = std::max(stored, r.nnz_C_peak);
            good = r.compatible && satisfies(A, r.x, rhs, opt.res_tol);
        }
        if (rank) *rank = Int(r.rank);
        if (entries) *entries = Int(stored);
        if (!r.compatible) {
            std::fill_n(x, n, kNaN);
            throw Problem{ABSP_INCOMPATIBLE, "the equations are incompatible: row " + std::to_string(r.failed_row) +
                                                 " (counted from 0) contradicts the previous ones"};
        }
        std::copy(r.x.begin(), r.x.end(), x);
        if (!good) throw Problem{ABSP_NOT_CONVERGED, "rounding errors are too large: x does not satisfy all the equations"};
        return ABSP_OK;
    });
}

int absp_dsparse_lstsq(absp_int m, absp_int n, const absp_int* row_ptr, const absp_int* col, const double* val, const double* b,
                       double dep_tol, double* x, double* residual, absp_int* rank) {
    return guarded([&]() -> int {
        require(m >= 0, 1, "m must be >= 0");
        require(n >= 0, 2, "n must be >= 0");
        const absla::SparseMatrix A = read_sparse(m, n, row_ptr, col, val, 3);
        check_input(b, m, 1, m, 6, "b is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 7, "dep_tol is NaN");
        check_output(x, n, 1, 8, "x is NULL");
        absla::BandedQrOptions opt;
        if (dep_tol >= 0) opt.dep_tol = dep_tol;
        return banded_qr([&] { return absla::least_squares_banded(A, Vector(b, b + m), opt); }, A.cols, x, residual, rank);
    });
}

int absp_dsparse_minnorm(absp_int m, absp_int n, const absp_int* row_ptr, const absp_int* col, const double* val, const double* b,
                         double dep_tol, double res_tol, double* x, double* residual, absp_int* rank) {
    return guarded([&]() -> int {
        require(m >= 0, 1, "m must be >= 0");
        require(n >= 0, 2, "n must be >= 0");
        const absla::SparseMatrix A = read_sparse(m, n, row_ptr, col, val, 3);
        check_input(b, m, 1, m, 6, "b is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 7, "dep_tol is NaN");
        require(!std::isnan(res_tol), 8, "res_tol is NaN");
        check_output(x, n, 1, 9, "x is NULL");
        absla::BandedQrOptions opt;
        if (dep_tol >= 0) opt.dep_tol = dep_tol;
        opt.res_tol = abspack::default_res_tol(res_tol);
        return banded_qr([&] { return absla::minimum_norm_banded(A, Vector(b, b + m), opt); }, A.cols, x, residual, rank);
    });
}

int absp_dbanded_solve(absp_int m, absp_int n, absp_int kl, absp_int ku, absp_int border_rows, absp_int border_cols, const double* ab,
                       absp_int ldab, const double* last_cols, absp_int ldc, const double* last_rows, absp_int ldr, const double* b,
                       double dep_tol, double res_tol, double* x, absp_int* rank) {
    return guarded([&]() -> int {
        const absla::BandShape shape = read_shape(m, n, kl, ku, border_rows, border_cols);
        const std::size_t mb = shape.band_rows(), nb = shape.band_cols();
        require(ldab > kl && ldab - kl > ku, 8, "ldab must be >= kl + ku + 1");
        check_ld(ldc, m - border_rows, 10, "ldc must be >= max(1, m - border_rows)");
        check_ld(ldr, border_rows, 12, "ldr must be >= max(1, border_rows)");
        const auto place = [&](std::size_t i, std::size_t j) { return ku + Int(i) - Int(j) + Int(j) * ldab; };
        for (std::size_t i = 0; i < mb; ++i)
            for (std::size_t j = shape.begin(i); j < shape.end(i); ++j)
                require(ab != nullptr && std::isfinite(ab[place(i, j)]), 7, "ab is NULL or contains NaN or infinity");
        check_input(last_cols, m - border_rows, border_cols, ldc, 9, "last_cols is NULL or contains NaN or infinity");
        check_input(last_rows, border_rows, n, ldr, 11, "last_rows is NULL or contains NaN or infinity");
        check_input(b, m, 1, m, 13, "b is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 14, "dep_tol is NaN");
        require(!std::isnan(res_tol), 15, "res_tol is NaN");
        check_output(x, n, 1, 16, "x is NULL");

        const Vector rhs(b, b + m);
        solve_band(shape, [&](std::size_t i, double* a) {
            if (i >= mb) {
                for (Int j = 0; j < n; ++j) a[j] = last_rows[Int(i - mb) + j * ldr];
                return;
            }
            for (std::size_t j = shape.begin(i); j < shape.end(i); ++j) a[j] = ab[place(i, j)];
            for (Int e = 0; e < border_cols; ++e) a[nb + std::size_t(e)] = last_cols[Int(i) + e * ldc];
        }, rhs, dep_tol, res_tol, x, rank);

        // Does x satisfy all the equations, with the tolerance used for the redundant ones?
        const double nx = absla::norm(x, shape.cols), tol = abspack::default_res_tol(res_tol);
        for (std::size_t i = 0; i < shape.rows; ++i) {
            double r = -b[i], size = 0;
            const auto add = [&](double a, std::size_t j) { r += a * x[j], size = std::hypot(size, a); };
            if (i >= mb)
                for (Int j = 0; j < n; ++j) add(last_rows[Int(i - mb) + j * ldr], std::size_t(j));
            else {
                for (std::size_t j = shape.begin(i); j < shape.end(i); ++j) add(ab[place(i, j)], j);
                for (Int e = 0; e < border_cols; ++e) add(last_cols[Int(i) + e * ldc], nb + std::size_t(e));
            }
            if (!absla::detail::equation_holds(r, b[i], size, nx, tol))
                throw Problem{ABSP_NOT_CONVERGED, "rounding errors are too large: x does not satisfy all the equations"};
        }
        return ABSP_OK;
    });
}

int absp_dbanded_rows(absp_int m, absp_int n, absp_int kl, absp_int ku, absp_int border_rows, absp_int border_cols, absp_drow row,
                      void* data, const double* b, double dep_tol, double res_tol, double* x, absp_int* rank) {
    return guarded([&]() -> int {
        const absla::BandShape shape = read_shape(m, n, kl, ku, border_rows, border_cols);
        const std::size_t mb = shape.band_rows();
        require(row != nullptr || m == 0 || n == 0, 7, "row is NULL");
        check_input(b, m, 1, m, 9, "b is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 10, "dep_tol is NaN");
        require(!std::isnan(res_tol), 11, "res_tol is NaN");
        check_output(x, n, 1, 12, "x is NULL");
        const Vector rhs(b, b + m);
        solve_band(shape, [&](std::size_t i, double* a) {
            if (row(Int(i), a, data) != 0) stopped();
            const auto check = [&](std::size_t begin, std::size_t end) {
                for (std::size_t j = begin; j < end; ++j)
                    if (!std::isfinite(a[j])) {
                        std::fill_n(x, n, kNaN);
                        throw Problem{ABSP_NOT_CONVERGED, "row " + std::to_string(i) + " (counted from 0) contains NaN or infinity"};
                    }
            };
            if (i >= mb) check(0, shape.cols);
            else check(shape.begin(i), shape.end(i)), check(shape.band_cols(), shape.cols);
        }, rhs, dep_tol, res_tol, x, rank);
        return ABSP_OK;
    });
}

int absp_dsparse_krylov(int method, absp_int m, absp_int n, const absp_int* row_ptr, const absp_int* col,
                        const double* val, const double* b, double tol, absp_int max_iter, absp_int restart,
                        double* x, absp_int* iterations, double* residual, double* history) {
    return guarded([&] {
        const KrylovArguments a{b, tol, max_iter, restart, x, iterations, residual, history};
        check_krylov(method, m, n, a, 7);
        return run_krylov(method, read_sparse(m, n, row_ptr, col, val, 4), a);
    });
}

int absp_dkrylov(int method, absp_int m, absp_int n, absp_dproduct product, void* data, const double* b, double tol,
                 absp_int max_iter, absp_int restart, double* x, absp_int* iterations, double* residual,
                 double* history) {
    return guarded([&] {
        const KrylovArguments a{b, tol, max_iter, restart, x, iterations, residual, history};
        check_krylov(method, m, n, a, 6);
        require(product != nullptr, 4, "product is NULL");
        return run_krylov(method, CallbackMatrix{std::size_t(m), std::size_t(n), product, data}, a);
    });
}

int absp_dsparse_kkt(absp_int n, absp_int k, const absp_int* G_row_ptr, const absp_int* G_col, const double* G_val,
                     const double* g, const absp_int* C_row_ptr, const absp_int* C_col, const double* C_val,
                     const double* c, double tol, double dep_tol, absp_int max_iter, double* p, double* lambda,
                     absp_int* rank, absp_int* iterations) {
    return guarded([&]() -> int {
        require(n >= 1, 1, "n must be >= 1");
        require(k >= 0, 2, "k must be >= 0");
        const absla::SparseMatrix G = read_sparse(n, n, G_row_ptr, G_col, G_val, 3);
        require(G.is_symmetric(1e-8), 5, "G is not symmetric");
        check_input(g, n, 1, n, 6, "g is NULL or contains NaN or infinity");
        const absla::SparseMatrix C = read_sparse(k, n, C_row_ptr, C_col, C_val, 7);
        check_input(c, k, 1, k, 10, "c is NULL or contains NaN or infinity");
        require(!std::isnan(tol), 11, "tol is NaN");
        require(!std::isnan(dep_tol), 12, "dep_tol is NaN");
        require(p != nullptr, 14, "p is NULL");

        absla::ProjectedCgOptions opt;
        if (tol > 0) opt.tol = tol;
        opt.dep_tol = one_by_one_tol(dep_tol);
        if (max_iter > 0) opt.max_iter = static_cast<std::size_t>(max_iter);
        const absla::SparseKktResult r =
            absla::solve_kkt_projected_cg(G, Vector(g, g + n), C, Vector(c, c + k), opt);
        if (rank) *rank = Int(r.rank);
        if (iterations) *iterations = Int(r.iterations);
        if (!r.compatible) {
            std::fill_n(p, n, kNaN);
            if (lambda) std::fill_n(lambda, k, kNaN);
            throw Problem{ABSP_INCOMPATIBLE, r.message};
        }
        std::copy(r.p.begin(), r.p.end(), p);
        if (lambda) std::copy(r.lambda.begin(), r.lambda.end(), lambda);
        if (r.indefinite)
            throw Problem{ABSP_NOT_POSITIVE_DEFINITE, "G is not positive definite on the null space of C"};
        return r.converged && all_finite(r.p) ? ABSP_OK : ABSP_NOT_CONVERGED;
    });
}

int absp_dnonlinear(int method, absp_int n, int whole, absp_dequations f, absp_dequations jacobian, void* data,
                    const double* x0, int safeguards, double tol, absp_int max_iter, double* x, double* fnorm,
                    absp_int* iterations, absp_int* evaluations) {
    return guarded([&]() -> int {
        require(method >= ABSP_NL_IMPLICIT_LU && method <= ABSP_NL_QUASI_NEWTON, 1, "unknown method");
        require(n >= 1, 2, "n must be >= 1");
        require(whole == 0 || whole == 1, 3, "whole must be 0 or 1");
        require(f != nullptr, 4, "f is NULL");
        check_input(x0, n, 1, n, 7, "x0 is NULL or contains NaN or infinity");
        require(safeguards == 0 || safeguards == 1, 8, "safeguards must be 0 or 1");
        require(!std::isnan(tol), 9, "tol is NaN");
        require(x != nullptr, 11, "x is NULL");

        Equations equations(n, whole != 0, f, jacobian, data);
        absla::NonlinearSystem sys;
        sys.n = static_cast<std::size_t>(n);
        sys.f = [&equations](std::size_t i, const Vector& y) { return equations.value(i, y); };
        if (jacobian) sys.grad = [&equations](std::size_t i, const Vector& y, double* g) { equations.gradient(i, y, g); };
        absla::NonlinearOptions opt;
        opt.derivatives = jacobian ? absla::Derivatives::Analytic : absla::Derivatives::ReducedFiniteDifference;
        opt.eps_f = tol > 0 ? tol : 1e-10;
        opt.max_iter = limited(max_iter, 100);

        const Vector start(x0, x0 + n);
        absla::NonlinearResult r;
        if (method == ABSP_NL_QUASI_NEWTON) {
            absla::QuasiNewtonOptions quasi;
            quasi.form = absla::QuasiNewtonForm::QRN9;
            // If F is always computed as a whole, one equation at a time would cost n times as much per iteration: then all of them
            // are taken at one point, which is Broyden's method.
            quasi.moving = whole == 0;
            r = safeguards ? absla::solve_quasi_newton_robust(sys, start, quasi, {}, opt)
                           : absla::solve_quasi_newton(sys, start, quasi, opt);
        } else {
            const absla::NonlinearMethod which = method == ABSP_NL_IMPLICIT_LU ? absla::NonlinearMethod::ImplicitLU
                                                 : method == ABSP_NL_HUANG     ? absla::NonlinearMethod::HuangOrthonormal
                                                                               : absla::NonlinearMethod::Newton;
            r = safeguards ? absla::solve_nonlinear_robust(sys, start, which, {}, opt)
                           : absla::solve_nonlinear(sys, start, which, opt);
        }
        std::copy(r.x.begin(), r.x.end(), x);
        if (fnorm) *fnorm = r.fnorm;
        if (iterations) *iterations = r.stats.iterations;
        if (evaluations) *evaluations = equations.evaluations();
        if (!r.converged) throw Problem{ABSP_NOT_CONVERGED, why(r.stop)};
        return ABSP_OK;
    });
}

int absp_dnonlinear_lstsq(int method, absp_int m, absp_int n, absp_dresiduals f, int derivatives, void* data,
                          const double* x0, double tol, absp_int max_iter, double* x, double* sum_squares,
                          absp_int* iterations, absp_int* evaluations) {
    return guarded([&]() -> int {
        require(method >= ABSP_NLS_PREDICTED && method <= ABSP_NLS_COLUMNS, 1, "unknown method");
        require(m >= 1, 2, "m must be >= 1");
        require(n >= 1, 3, "n must be >= 1");
        require(f != nullptr, 4, "f is NULL");
        require(derivatives == 0 || derivatives == 1, 5, "derivatives must be 0 or 1");
        check_input(x0, n, 1, n, 7, "x0 is NULL or contains NaN or infinity");
        require(!std::isnan(tol), 8, "tol is NaN");
        require(x != nullptr, 10, "x is NULL");

        absla::LeastSquaresProblem problem;
        problem.m = static_cast<std::size_t>(m);
        problem.n = static_cast<std::size_t>(n);
        Int calls = 0;
        problem.f = [&](const Vector& y, Vector& out) {
            ++calls;
            if (f(y.data(), nullptr, out.data(), data) != 0) stopped();
        };
        if (derivatives)
            problem.jvp = [&](const Vector& y, const Vector& d, Vector& out) {
                if (f(y.data(), d.data(), out.data(), data) != 0) stopped();
            };
        absla::NonlinearLsOptions opt;
        opt.sweep = method == ABSP_NLS_PREDICTED   ? absla::LsSweep::Predicted
                    : method == ABSP_NLS_REFRESHED ? absla::LsSweep::Refreshed
                    : method == ABSP_NLS_COLUMNS   ? absla::LsSweep::Columns
                                                   : absla::LsSweep::Frozen;
        if (tol > 0) opt.gtol = tol;
        opt.max_iter = limited(max_iter, opt.max_iter);
        const absla::NonlinearLsResult r = absla::solve_nonlinear_least_squares(problem, Vector(x0, x0 + n), opt);

        std::copy(r.x.begin(), r.x.end(), x);
        if (sum_squares) *sum_squares = r.F;
        if (iterations) *iterations = r.stats.sweeps;
        if (evaluations) *evaluations = calls;
        if (r.converged) return ABSP_OK;
        throw Problem{ABSP_NOT_CONVERGED,
                      r.stop == absla::LsStop::MaxIterations ? "max_iter reached before the tolerance"
                      : r.stop == absla::LsStop::SmallStep   ? "the steps became too small before reaching a stationary point"
                                                             : "values that are not finite, or derivatives all zero"};
    });
}

int absp_dminimize(absp_int n, absp_int m, absp_int k, absp_dobjective f, int derivatives, void* data, const double* A,
                   absp_int lda, const double* b, const double* C, absp_int ldc, const double* d, const double* x0,
                   double tol, absp_int max_iter, double* x, double* y, double* z, double* value, absp_int* iterations,
                   absp_int* evaluations) {
    return guarded([&]() -> int {
        check_constraints(n, m, k, A, lda, b, C, ldc, d, 7);
        require(n >= 1, 1, "n must be >= 1");
        require(f != nullptr, 4, "f is NULL");
        require(derivatives == 0 || derivatives == 1, 5, "derivatives must be 0 or 1");
        check_input(x0, n, 1, n, 13, "x0 is NULL or contains NaN or infinity");
        require(!std::isnan(tol), 14, "tol is NaN");
        require(x != nullptr, 16, "x is NULL");

        Int calls = 0;
        const auto at = [&](const Vector& p, double* gradient) {
            double v = kNaN;
            ++calls;
            if (f(p.data(), &v, gradient, data) != 0) stopped();
            return v;
        };
        double reach = 0;          // the largest coordinate met, the scale of the steps for the unknowns close to zero
        // Central differences: with steps of the order of the cube root of the precision the error is about 1e-10.  If f is
        // not defined on one side, the difference with the point itself is used.
        const auto by_differences = [&](const Vector& p, Vector& g) {
            const double v = at(p, nullptr);
            if (!std::isfinite(v)) return v;
            reach = std::max(reach, absla::detail::max_abs(p));
            Vector q(p);
            for (std::size_t j = 0; j < q.size(); ++j) {
                const double h = 6e-6 * (reach > 0 ? std::max(std::fabs(p[j]), 0.1 * reach) : 1.0);
                q[j] = p[j] + h;
                const double right = q[j], up = at(q, nullptr);
                q[j] = p[j] - h;
                const double left = q[j], down = at(q, nullptr);
                q[j] = p[j];
                g[j] = !std::isfinite(up)     ? (v - down) / (p[j] - left)
                       : !std::isfinite(down) ? (up - v) / (right - p[j])
                                              : (up - down) / (right - left);
            }
            return v;
        };
        const absla::Objective objective = [&](const Vector& p, Vector& g) {
            return derivatives ? at(p, g.data()) : by_differences(p, g);
        };
        absla::FeasibleDirectionOptions opt;
        if (tol > 0) opt.tol = tol;
        opt.max_iter = max_iter > 0 ? static_cast<std::size_t>(max_iter) : 200 + 20 * static_cast<std::size_t>(n + k);
        const absla::FeasibleDirectionResult r = absla::minimize_linear_constraints(
            objective, constraint_rows(n, m, k, A, lda, b, C, ldc, d), Vector(x0, x0 + n), opt);

        using Status = absla::FeasibleDirectionResult::Status;
        const bool empty = r.status == Status::Infeasible;
        for (Int j = 0; j < n; ++j) x[j] = empty ? kNaN : r.x[j];
        if (y)
            for (Int i = 0; i < m; ++i) y[i] = empty ? kNaN : 0.0 - r.lambda[i];   // 0 - 0 is +0, -0 is not
        if (z)
            for (Int i = 0; i < k; ++i) z[i] = empty ? kNaN : std::max(0.0, r.lambda[m + i]);
        if (value) *value = empty ? kNaN : r.f;
        if (iterations) *iterations = Int(r.iterations);
        if (evaluations) *evaluations = calls;
        switch (r.status) {
            case Status::Converged:
                if (all_finite(r.x) && all_finite(r.lambda)) return ABSP_OK;
                throw Problem{ABSP_NOT_CONVERGED, "overflow"};
            case Status::Infeasible: return ABSP_INCOMPATIBLE;
            case Status::Unbounded: return ABSP_UNBOUNDED;
            case Status::Undefined:
                throw Problem{ABSP_NOT_CONVERGED, "f or its gradient is not finite at the starting point, or at the point that "
                                                  "satisfies the constraints nearest to it"};
            case Status::NoStart:
                throw Problem{ABSP_NOT_CONVERGED, "no point that satisfies the constraints was found, nor a proof that there is none"};
            case Status::IterationLimit: throw Problem{ABSP_NOT_CONVERGED, "max_iter reached before the tolerance"};
            default:
                throw Problem{ABSP_NOT_CONVERGED, "f does not decrease any more, but x does not satisfy the test: is the gradient "
                                                  "right, and f smooth?"};
        }
    });
}

int absp_dsparse_secant(int method, absp_int m, absp_int n, const absp_int* row_ptr, const absp_int* col, const double* val,
                        const int* fixed, const double* d, const double* y, double* new_val, absp_int* failed) {
    return guarded([&]() -> int {
        require(method >= ABSP_SECANT_EXPLICIT && method <= ABSP_SECANT_DEFINITE, 1, "unknown method");
        const bool symmetric = method != ABSP_SECANT_GENERAL;
        require(m >= 0, 2, "m must be >= 0");
        require(n >= 0, 3, "n must be >= 0");
        require(!symmetric || m == n, 3, "a symmetric method needs a square matrix");
        std::vector<Int> from;
        absla::SparseMatrix B = read_pattern(m, n, row_ptr, col, 4, false, from);
        const Int entries = Int(B.nnz());
        check_input(val, entries, 1, entries, 6, "val is NULL or contains NaN or infinity");
        for (std::size_t q = 0; q < from.size(); ++q) B.val[q] = val[from[q]];
        absla::SecantOptions opt;
        if (fixed)
            for (Int q : from) opt.fixed.push_back(fixed[q] != 0);
        if (symmetric) {
            const std::vector<std::size_t> back = require_symmetric(B, 5);
            for (std::size_t q = 0; q < back.size(); ++q) {
                require(B.val[q] == B.val[back[q]], 6, "the matrix is not symmetric");
                require(!fixed || opt.fixed[q] == opt.fixed[back[q]], 7, "fixed is not symmetric");
            }
        }
        check_input(d, n, 1, n, 8, "d is NULL or contains NaN or infinity");
        check_input(y, m, 1, m, 9, "y is NULL or contains NaN or infinity");
        require(new_val != nullptr || entries == 0, 10, "new_val is NULL");

        const Vector step(d, d + n), change(y, y + m);
        absla::SecantResult r = method == ABSP_SECANT_GENERAL        ? absla::secant_update(std::move(B), step, change, opt)
                                : method == ABSP_SECANT_LEAST_CHANGE ? absla::least_change_secant_update(std::move(B), step, change, opt)
                                                                     : absla::symmetric_secant_update(std::move(B), step, change, opt);
        bool definite = true;
        if (method == ABSP_SECANT_DEFINITE && r.compatible && all_finite(r.B.val)) {
            absla::SparseMatrix P = r.B;
            definite = absla::make_definite(P, step, opt) && all_finite(P.val);
            if (definite) r.B = std::move(P);
        }
        for (std::size_t q = 0; q < from.size(); ++q) new_val[from[q]] = r.B.val[q];
        if (failed) *failed = r.compatible ? -1 : Int(*std::min_element(r.failed_rows.begin(), r.failed_rows.end()));
        if (!all_finite(r.B.val)) throw Problem{ABSP_NOT_CONVERGED, "overflow"};
        return !r.compatible ? ABSP_INCOMPATIBLE : definite ? ABSP_OK : ABSP_NOT_POSITIVE_DEFINITE;
    });
}

int absp_dsparse_minimize(int method, absp_int n, const absp_int* row_ptr, const absp_int* col, absp_dobjective f, void* data,
                          const double* x0, double tol, absp_int max_iter, double* x, double* value, double* gradient,
                          absp_int* iterations, absp_int* evaluations) {
    return guarded([&]() -> int {
        absla::SparseMinimizeOptions opt;
        switch (method) {
            case ABSP_SECANT_EXPLICIT: opt.hessian = absla::SparseHessian::Explicit; break;
            case ABSP_SECANT_LEAST_CHANGE: opt.hessian = absla::SparseHessian::LeastChange; break;
            case ABSP_HESSIAN_DIFFERENCES: opt.hessian = absla::SparseHessian::Differences; break;
            default: throw BadArgument{1, "unknown method, or not suitable for a minimisation"};
        }
        require(n >= 1, 2, "n must be >= 1");
        std::vector<Int> from;
        const absla::SparseMatrix pattern = read_pattern(n, n, row_ptr, col, 3, true, from);
        require_symmetric(pattern, 4);
        require(f != nullptr, 5, "f is NULL");
        check_input(x0, n, 1, n, 7, "x0 is NULL or contains NaN or infinity");
        require(!std::isnan(tol), 8, "tol is NaN");
        require(x != nullptr, 10, "x is NULL");
        if (tol > 0) opt.tol = tol;
        opt.max_iter = limited(max_iter, opt.max_iter);

        const auto objective = [&](const Vector& p, Vector& g) {
            double v = kNaN;
            if (f(p.data(), &v, g.data(), data) != 0) stopped();
            return v;
        };
        const absla::SparseMinimizeResult r = absla::minimize_sparse(objective, pattern, Vector(x0, x0 + n), opt);
        std::copy(r.x.begin(), r.x.end(), x);
        if (value) *value = r.f;
        if (gradient) std::copy(r.g.begin(), r.g.end(), gradient);
        if (iterations) *iterations = r.iterations;
        if (evaluations) *evaluations = Int(r.evaluations);
        using Status = absla::SparseMinimizeStatus;
        switch (r.status) {
            case Status::Converged: return ABSP_OK;
            case Status::IterationLimit: throw Problem{ABSP_NOT_CONVERGED, "max_iter reached before the tolerance"};
            case Status::Undefined: throw Problem{ABSP_NOT_CONVERGED, "f or its gradient is not finite at the starting point"};
            default:
                throw Problem{ABSP_NOT_CONVERGED, "f does not decrease any more, but the gradient is not small: is the gradient "
                                                  "right, and f smooth?"};
        }
    });
}

}  // extern "C"
