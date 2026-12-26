// abspack.cpp - implementation of the C interface declared in abspack.h.
//
// Every function does the same three things: check the arguments, call the algorithm, translate the
// outcome into a status code.  No C++ exception ever leaves the library.
#include "abspack.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absla/diophantine.hpp"
#include "absla/incremental.hpp"
#include "absla/integer_inequalities.hpp"
#include "absla/kkt.hpp"
#include "absla/limited_memory.hpp"
#include "absla/linear_inequalities.hpp"
#include "absla/linear_programming.hpp"
#include "absla/quadratic_programming.hpp"
#include "absla/stochastic.hpp"
#include "absla/subclasses.hpp"
#include "interface.hpp"
#include "kernels.hpp"

using abspack::Array;
using abspack::Int;
using namespace abspack::c_api;

std::string& abspack::c_api::last_error() {
    thread_local std::string text;
    return text;
}

struct absp_dstream {
    Int n = 0;
    std::unique_ptr<absla::IncrementalLx> basic;       // exactly one of the two is set
    std::unique_ptr<absla::StreamingHuang> min_norm;
    bool editable = false;                             // `basic` was built with removable = true
    absla::Vector rhs;                                 // if editable: b of the equations held
    bool broken = false;                               // a change was interrupted: see Change below
};

struct absp_integers {
    absla::IntegerMatrix M;
};

namespace {

// The arguments shared by absp_?solve, absp_?minnorm and absp_?lstsq have the same positions.
template <class T>
void check_system(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B, Int ldb, double dep_tol) {
    require(m >= 0, 1, "m must be >= 0");
    require(n >= 0, 2, "n must be >= 0");
    require(nrhs >= 0, 3, "nrhs must be >= 0");
    check_ld(lda, m, 5, "lda must be >= max(1,m)");
    check_ld(ldb, m, 7, "ldb must be >= max(1,m)");
    check_input(A, m, n, lda, 4, "A is NULL or contains NaN or infinity");
    check_input(B, m, nrhs, ldb, 6, "B is NULL or contains NaN or infinity");
    require(!std::isnan(dep_tol), 8, "dep_tol is NaN");
}

absla::Matrix to_rows(Int m, Int n, const double* A, Int lda) {
    absla::Matrix R(static_cast<std::size_t>(m), static_cast<std::size_t>(n));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) R(i, j) = A[i + j * lda];
    return R;
}

template <class R> const std::complex<R>* pairs(const R* A) { return reinterpret_cast<const std::complex<R>*>(A); }
template <class R> std::complex<R>* pairs(R* A) { return reinterpret_cast<std::complex<R>*>(A); }

template <class T>
int solve(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B,
                Int ldb, double dep_tol, double res_tol, T* X, Int ldx, Int* rank) {
    return guarded([&] {
        check_system(m, n, nrhs, A, lda, B, ldb, dep_tol);
        require(!std::isnan(res_tol), 9, "res_tol is NaN");
        check_output(X, n, nrhs, 10, "X is NULL");
        check_ld(ldx, n, 11, "ldx must be >= max(1,n)");
        const abspack::LxOf<T> f =
            abspack::implicit_lx(m, n, nrhs, A, lda, B, ldb, abspack::default_lx_tol<T>(dep_tol, m, n), nullptr,
                                 dep_tol < 0);     // a tolerance chosen by the caller is applied as it is
        f.solution(X, ldx);
        if (rank) *rank = f.rank;
        return abspack::compatible(f.dependent_rows, n, nrhs, A, lda, B, ldb, X, ldx,
                                   abspack::default_res_tol<T>(res_tol)) ? ABSP_OK : ABSP_INCOMPATIBLE;
    });
}

template <class T>
int minnorm(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B,
                  Int ldb, double dep_tol, double res_tol, T* X, Int ldx, Int* rank) {
    return guarded([&] {
        check_system(m, n, nrhs, A, lda, B, ldb, dep_tol);
        require(!std::isnan(res_tol), 9, "res_tol is NaN");
        check_output(X, n, nrhs, 10, "X is NULL");
        check_ld(ldx, n, 11, "ldx must be >= max(1,n)");
        const std::vector<T> At = abspack::transposed(m, n, A, lda);
        const abspack::HuangOf<T> f = abspack::huang_factor(n, m, At.data(), std::max<Int>(1, n),
                                                       abspack::default_huang_tol<T>(dep_tol));
        abspack::huang_min_norm(f, nrhs, B, ldb, X, ldx);
        if (rank) *rank = f.rank;
        return abspack::compatible(f.dependent, n, nrhs, A, lda, B, ldb, X, ldx,
                                   abspack::default_res_tol<T>(res_tol)) ? ABSP_OK : ABSP_INCOMPATIBLE;
    });
}

template <class T>
int lstsq(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B,
                Int ldb, double dep_tol, T* X, Int ldx, Int* rank) {
    return guarded([&] {
        check_system(m, n, nrhs, A, lda, B, ldb, dep_tol);
        check_output(X, n, nrhs, 9, "X is NULL");
        check_ld(ldx, n, 10, "ldx must be >= max(1,n)");
        const Int r = abspack::least_squares(m, n, nrhs, A, lda, B, ldb,
                                             abspack::default_huang_tol<T>(dep_tol), X, ldx);
        if (rank) *rank = r;
        return ABSP_OK;
    });
}

template <class T>
int nullspace(Int m, Int n, const T* A, Int lda, double dep_tol, T* Z,
                    Int ldz, Int* rank) {
    return guarded([&] {
        require(m >= 0, 1, "m must be >= 0");
        require(n >= 0, 2, "n must be >= 0");
        check_ld(lda, m, 4, "lda must be >= max(1,m)");
        check_input(A, m, n, lda, 3, "A is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 5, "dep_tol is NaN");
        if (Z) check_ld(ldz, n, 7, "ldz must be >= max(1,n)");
        const abspack::LxOf<T> f =
            abspack::implicit_lx(m, n, 0, A, lda, nullptr, 1, abspack::default_lx_tol<T>(dep_tol, m, n), nullptr,
                                 dep_tol < 0);
        if (Z) f.null_space(Z, ldz);
        if (rank) *rank = f.rank;
        return ABSP_OK;
    });
}

// ---- random right-hand side ---------------------------------------------------------------------

// Reads a covariance matrix (k x k) and checks it.  NULL means zero.
absla::Matrix covariance(const double* C, Int k, Int ld, int position, const char* what) {
    if (C == nullptr || k == 0) return {};
    check_ld(ld, k, position + 1, "leading dimension must be >= its number of rows");
    check_input(C, k, k, ld, position, what);
    const absla::Matrix R = to_rows(k, k, C, ld);
    try {
        absla::detail::check_law({absla::Vector(static_cast<std::size_t>(k)), R}, static_cast<std::size_t>(k), what);
    } catch (const std::invalid_argument&) {
        throw BadArgument{position, what};
    }
    return R;
}
void fill_nan(double* A, Int m, Int n, Int ld) {
    if (A == nullptr) return;
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) A[i + j * ld] = std::numeric_limits<double>::quiet_NaN();
}
// The factors A = L Q^T of absla/normal_equations.hpp, computed by the blocked kernel.  A stored by rows is A^T
// stored by columns, which is what the kernel wants.
absla::HuangFactors blocked_huang_factors(const absla::Matrix& A, double dep_tol) {
    const Int m = Int(A.rows), n = Int(A.cols);
    const abspack::Huang f = abspack::huang_factor(n, m, A.data.data(), n, absla::resolve_tol(dep_tol, A.rows, A.cols));
    absla::HuangFactors out;
    out.m = A.rows, out.n = A.cols;
    out.rows.assign(f.columns.begin(), f.columns.end());
    for (Int t = 0; t < f.rank; ++t) out.Q.emplace_back(f.Q.data() + t * n, f.Q.data() + (t + 1) * n);
    out.L.resize(A.rows);
    for (Int i = 0; i < m; ++i) out.L[i].assign(f.R.data() + i * f.ldr, f.R.data() + i * f.ldr + f.rank);
    for (std::size_t i = 0; i < A.rows; ++i) out.row_norm.push_back(absla::norm(A.row(i), A.cols));
    return out;
}

void to_columns(const absla::Matrix& R, double* A, Int ld) {
    if (A == nullptr) return;
    for (std::size_t i = 0; i < R.rows; ++i)
        for (std::size_t j = 0; j < R.cols; ++j) A[static_cast<Int>(i) + static_cast<Int>(j) * ld] = R(i, j);
}

// ---- streams -----------------------------------------------------------------------------------------

// A change of a stream touches several arrays.  If memory ends in the middle they no longer agree with each other, and
// a later call could read outside them: the stream is marked, and accepts only absp_dstream_free.
void require_whole(const absp_dstream* stream) {
    if (stream->broken) throw Problem{ABSP_NO_MEMORY, "an earlier call on this stream ran out of memory: release it"};
}
class Change {
public:
    explicit Change(absp_dstream* stream) : stream_(stream) { stream_->broken = true; }
    void done() { stream_->broken = false; }           // not called when an exception is thrown
private:
    absp_dstream* stream_;
};

// Streams that can be changed.

absla::IncrementalLx& editable(absp_dstream* stream) {
    require(stream != nullptr, 1, "stream is NULL");
    require(stream->editable, 1, "the stream was not created with ABSP_STREAM_EDITABLE");
    require_whole(stream);
    return *stream->basic;
}

// ---- integers ----------------------------------------------------------------------------------------

absla::IntegerMatrix integer_rows(Int m, Int n, const int64_t* A, Int lda) {
    absla::IntegerMatrix R(static_cast<std::size_t>(m), static_cast<std::size_t>(n));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) R(i, j) = absla::BigInt(static_cast<long long>(A[i + j * lda]));
    return R;
}
absla::IntegerVector integer_column(const int64_t* v, Int n) {
    absla::IntegerVector r;
    for (Int i = 0; i < n; ++i) r.push_back(absla::BigInt(static_cast<long long>(v[i])));
    return r;
}
// The checks common to the integer functions, whose first four arguments are the same.
void check_integer_matrix(Int m, Int n, const int64_t* A, Int lda) {
    require(m >= 0, 1, "m must be >= 0");
    require(n >= 0, 2, "n must be >= 0");
    require(A != nullptr || m == 0 || n == 0, 3, "A is NULL");
    check_ld(lda, m, 4, "lda must be >= max(1,m)");
}
absla::DiophantineOptions reduction_options(int reduction, int position) {
    absla::DiophantineOptions opt;
    switch (reduction) {
        case ABSP_REDUCE_EACH_STEP: opt.reduction = absla::Reduction::EveryStep; break;
        case ABSP_REDUCE_AT_END: opt.reduction = absla::Reduction::Final; break;
        case ABSP_REDUCE_NEVER: opt.reduction = absla::Reduction::None; break;
        default: throw BadArgument{position, "unknown reduction"};
    }
    return opt;
}
std::unique_ptr<absp_integers> make_integers(absla::IntegerMatrix M) {
    auto p = std::make_unique<absp_integers>();
    p->M = std::move(M);
    return p;
}

}  // namespace

extern "C" {

int absp_version(void) { return 10000 * ABSP_VERSION_MAJOR + 100 * ABSP_VERSION_MINOR + ABSP_VERSION_PATCH; }

const char* absp_blas(void) { return abspack::blas_name(); }

const char* absp_status_string(int status) {
    switch (status) {
        case ABSP_OK: return "success";
        case ABSP_INCOMPATIBLE: return "the equations are incompatible";
        case ABSP_SINGULAR: return "the minimiser does not exist or is not unique";
        case ABSP_NOT_CONVERGED: return "the iteration did not converge";
        case ABSP_NOT_POSITIVE_DEFINITE: return "the matrix is not positive definite";
        case ABSP_NO_INTEGER_SOLUTION: return "the equations have no integer solution";
        case ABSP_TOO_LARGE: return "a result does not fit in 64 bits";
        case ABSP_STOPPED: return "a function supplied by the caller asked to stop";
        case ABSP_UNBOUNDED: return "the objective has no minimum";
        case ABSP_DEPENDENT_ROWS: return "the rows of A are linearly dependent";
        case ABSP_NO_MEMORY: return "not enough memory";
        case ABSP_INTERNAL: return "internal error";
        default: return status < 0 && status > ABSP_NO_MEMORY ? "invalid argument" : "unknown status";
    }
}

const char* absp_last_error(void) { return last_error().c_str(); }

// The four problems of linear algebra, for the four types of number.  Complex numbers cross the interface as pairs (real,
// imaginary); std::complex is stored in the same way, by the C++ standard.
int absp_ssolve(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                absp_int ldb, double dep_tol, double res_tol, float* X, absp_int ldx, absp_int* rank) {
    return solve(m, n, nrhs, A, lda, B, ldb, dep_tol, res_tol, X, ldx, rank);
}
int absp_dsolve(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                absp_int ldb, double dep_tol, double res_tol, double* X, absp_int ldx, absp_int* rank) {
    return solve(m, n, nrhs, A, lda, B, ldb, dep_tol, res_tol, X, ldx, rank);
}
int absp_csolve(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                absp_int ldb, double dep_tol, double res_tol, float* X, absp_int ldx, absp_int* rank) {
    return solve(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, res_tol, pairs(X), ldx, rank);
}
int absp_zsolve(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                absp_int ldb, double dep_tol, double res_tol, double* X, absp_int ldx, absp_int* rank) {
    return solve(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, res_tol, pairs(X), ldx, rank);
}

int absp_sminnorm(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                  absp_int ldb, double dep_tol, double res_tol, float* X, absp_int ldx, absp_int* rank) {
    return minnorm(m, n, nrhs, A, lda, B, ldb, dep_tol, res_tol, X, ldx, rank);
}
int absp_dminnorm(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                  absp_int ldb, double dep_tol, double res_tol, double* X, absp_int ldx, absp_int* rank) {
    return minnorm(m, n, nrhs, A, lda, B, ldb, dep_tol, res_tol, X, ldx, rank);
}
int absp_cminnorm(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                  absp_int ldb, double dep_tol, double res_tol, float* X, absp_int ldx, absp_int* rank) {
    return minnorm(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, res_tol, pairs(X), ldx, rank);
}
int absp_zminnorm(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                  absp_int ldb, double dep_tol, double res_tol, double* X, absp_int ldx, absp_int* rank) {
    return minnorm(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, res_tol, pairs(X), ldx, rank);
}

int absp_slstsq(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                absp_int ldb, double dep_tol, float* X, absp_int ldx, absp_int* rank) {
    return lstsq(m, n, nrhs, A, lda, B, ldb, dep_tol, X, ldx, rank);
}
int absp_dlstsq(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                absp_int ldb, double dep_tol, double* X, absp_int ldx, absp_int* rank) {
    return lstsq(m, n, nrhs, A, lda, B, ldb, dep_tol, X, ldx, rank);
}
int absp_clstsq(absp_int m, absp_int n, absp_int nrhs, const float* A, absp_int lda, const float* B,
                absp_int ldb, double dep_tol, float* X, absp_int ldx, absp_int* rank) {
    return lstsq(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, pairs(X), ldx, rank);
}
int absp_zlstsq(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                absp_int ldb, double dep_tol, double* X, absp_int ldx, absp_int* rank) {
    return lstsq(m, n, nrhs, pairs(A), lda, pairs(B), ldb, dep_tol, pairs(X), ldx, rank);
}

int absp_snullspace(absp_int m, absp_int n, const float* A, absp_int lda, double dep_tol, float* Z,
                    absp_int ldz, absp_int* rank) {
    return nullspace(m, n, A, lda, dep_tol, Z, ldz, rank);
}
int absp_dnullspace(absp_int m, absp_int n, const double* A, absp_int lda, double dep_tol, double* Z,
                    absp_int ldz, absp_int* rank) {
    return nullspace(m, n, A, lda, dep_tol, Z, ldz, rank);
}
int absp_cnullspace(absp_int m, absp_int n, const float* A, absp_int lda, double dep_tol, float* Z,
                    absp_int ldz, absp_int* rank) {
    return nullspace(m, n, pairs(A), lda, dep_tol, pairs(Z), ldz, rank);
}
int absp_znullspace(absp_int m, absp_int n, const double* A, absp_int lda, double dep_tol, double* Z,
                    absp_int ldz, absp_int* rank) {
    return nullspace(m, n, pairs(A), lda, dep_tol, pairs(Z), ldz, rank);
}

int absp_dlstsq_refined(absp_int m, absp_int n, absp_int nrhs, const double* A, absp_int lda, const double* B,
                        absp_int ldb, double dep_tol, double* X, absp_int ldx, absp_int* rank, double* change) {
    return guarded([&]() -> int {
        check_system(m, n, nrhs, A, lda, B, ldb, dep_tol);
        check_output(X, n, nrhs, 9, "X is NULL");
        check_ld(ldx, n, 10, "ldx must be >= max(1,n)");
        const abspack::Refined f = abspack::least_squares_refined(m, n, nrhs, A, lda, B, ldb, dep_tol, X, ldx);
        if (f.rank < std::min(m, n)) {                 // not of full rank: the ordinary solution
            const Int r = abspack::least_squares(m, n, nrhs, A, lda, B, ldb, abspack::default_huang_tol(dep_tol), X, ldx);
            if (rank) *rank = r;
            if (change) std::fill_n(change, nrhs, std::numeric_limits<double>::quiet_NaN());
            throw Problem{ABSP_NOT_CONVERGED, "A has not full rank: X is the solution of absp_dlstsq, not refined"};
        }
        if (rank) *rank = f.rank;
        if (change) std::copy(f.change.begin(), f.change.end(), change);
        for (char ok : f.converged)
            if (!ok) throw Problem{ABSP_NOT_CONVERGED, "the refinement did not converge: A is too ill conditioned"};
        return ABSP_OK;
    });
}

// The null-space method of absla/kkt.hpp, with matrix products.  One implicit LX run on C p = c gives a
// feasible point p0 and a basis Z of the feasible directions; p = p0 + Z q, with
// (Z'GZ) q = Z'(g - G p0).  The multipliers solve C' lambda = g - G p, of which it is enough to keep
// the independent constraints and the pivot unknowns (a square nonsingular system).
int absp_dkkt(absp_int n, absp_int k, const double* G, absp_int ldg, const double* g, const double* C,
              absp_int ldc, const double* c, double dep_tol, double res_tol, double* p, double* lambda,
              absp_int* rank) {
    return guarded([&] {
        require(n >= 0, 1, "n must be >= 0");
        require(k >= 0, 2, "k must be >= 0");
        check_ld(ldg, n, 4, "ldg must be >= max(1,n)");
        check_ld(ldc, k, 7, "ldc must be >= max(1,k)");
        check_input(G, n, n, ldg, 3, "G is NULL or contains NaN or infinity");
        check_input(g, n, 1, n, 5, "g is NULL or contains NaN or infinity");
        check_input(C, k, n, ldc, 6, "C is NULL or contains NaN or infinity");
        check_input(c, k, 1, k, 8, "c is NULL or contains NaN or infinity");
        require(!std::isnan(dep_tol), 9, "dep_tol is NaN");
        require(!std::isnan(res_tol), 10, "res_tol is NaN");
        check_output(p, n, 1, 11, "p is NULL");
        using abspack::gemm;
        const Int ld = std::max<Int>(1, n), ldk = std::max<Int>(1, k);

        const abspack::Lx f =
            abspack::implicit_lx(k, n, 1, C, ldc, c, ldk, abspack::default_lx_tol(dep_tol, k, n));
        f.solution(p, ld);
        if (rank) *rank = f.rank;
        if (lambda) std::fill(lambda, lambda + k, 0.0);
        if (!abspack::compatible(f.dependent_rows, n, 1, C, ldc, c, ldk, p, ld, abspack::default_res_tol(res_tol)))
            return int(ABSP_INCOMPATIBLE);

        Array residual(g, g + n);                                         // g - G p
        const Int nz = n - f.rank;
        if (nz > 0) {
            gemm(false, n, 1, n, -1.0, G, ldg, p, ld, 1.0, residual.data(), ld);
            Array Z(std::size_t(n * nz)), GZ(Z.size()), M(std::size_t(nz * nz)), rhs(static_cast<std::size_t>(nz)), q(rhs.size());
            f.null_space(Z.data(), n);
            gemm(false, n, nz, n, 1.0, G, ldg, Z.data(), n, 0.0, GZ.data(), n);
            gemm(true, nz, nz, n, 1.0, Z.data(), n, GZ.data(), n, 0.0, M.data(), nz);
            gemm(true, nz, 1, n, 1.0, Z.data(), n, residual.data(), n, 0.0, rhs.data(), nz);
            // If Z'GZ is singular the computed M may contain rounding errors only, or a row of them.  Compared with
            // its own size such a row looks perfectly good, so the size of the terms that cancel is needed.
            absla::Matrix columns(static_cast<std::size_t>(nz), static_cast<std::size_t>(n));      // row i = i-th column of Z
            std::copy(Z.begin(), Z.end(), columns.data.begin());
            const absla::Vector noise = f.rank ? absla::detail::reduced_matrix_noise(to_rows(n, n, G, ldg), columns)
                                               : absla::Vector(static_cast<std::size_t>(nz), 0.0);
            const abspack::Lx reduced = abspack::implicit_lx(nz, nz, 1, M.data(), nz, rhs.data(), nz,
                                                             abspack::default_lx_tol(dep_tol, nz, nz), noise.data());
            if (reduced.rank < nz) return int(ABSP_SINGULAR);
            reduced.solution(q.data(), nz);
            gemm(false, n, 1, nz, 1.0, Z.data(), n, q.data(), nz, 1.0, p, ld);
        }
        if (lambda && f.rank > 0) {
            const Int r = f.rank;
            residual.assign(g, g + n);
            gemm(false, n, 1, n, -1.0, G, ldg, p, ld, 1.0, residual.data(), ld);
            Array Bt(std::size_t(r * r)), rhs(static_cast<std::size_t>(r)), l(rhs.size());
            for (Int i = 0; i < r; ++i) {
                for (Int t = 0; t < r; ++t) Bt[t + i * r] = C[f.rows[i] + f.order[t] * ldc];
                rhs[i] = residual[f.order[i]];
            }
            abspack::implicit_lx(r, r, 1, Bt.data(), r, rhs.data(), r, 0.0).solution(l.data(), r);
            for (Int i = 0; i < r; ++i) lambda[f.rows[i]] = l[i];
        }
        return int(ABSP_OK);
    });
}

int absp_dlp(absp_int m, absp_int n, const double* A, absp_int lda, const double* b, const double* c,
             const double* u, double tol, absp_int max_iter, double* x, double* y, double* objective,
             absp_int* iterations) {
    return guarded([&] {
        require(m >= 1, 1, "m must be >= 1");
        require(n >= 1, 2, "n must be >= 1");
        check_ld(lda, m, 4, "lda must be >= m");
        check_input(A, m, n, lda, 3, "A is NULL or contains NaN or infinity");
        check_input(b, m, 1, m, 5, "b is NULL or contains NaN or infinity");
        check_input(c, n, 1, n, 6, "c is NULL or contains NaN or infinity");
        if (u)
            for (Int j = 0; j < n; ++j) require(u[j] > 0, 7, "the upper bounds must be positive");
        require(!std::isnan(tol), 8, "tol is NaN");
        require(x != nullptr, 10, "x is NULL");

        absla::StandardLp lp;
        lp.A = to_rows(m, n, A, lda);
        lp.b.assign(b, b + m);
        lp.c.assign(c, c + n);
        if (u) lp.u.assign(u, u + n);
        absla::LpOptions opt;
        if (tol > 0) opt.tol = tol;
        if (max_iter > 0) opt.max_iter = int(std::min<Int>(max_iter, 1000000));
        opt.factorize = blocked_huang_factors;
        const absla::LpResult r = absla::solve_lp(lp, opt);

        const double nan = std::numeric_limits<double>::quiet_NaN();
        const bool found = !r.x.empty();               // false if infeasible, or if the very first point overflowed
        const bool unbounded = r.status == absla::LpStatus::Unbounded;
        for (Int j = 0; j < n; ++j) x[j] = unbounded ? r.ray[j] : found ? r.x[j] : nan;
        if (y)
            for (Int i = 0; i < m; ++i) y[i] = r.y.empty() ? nan : r.y[i];
        if (objective) *objective = found || r.status == absla::LpStatus::Infeasible ? r.objective : nan;
        if (iterations) *iterations = r.iterations;
        switch (r.status) {
            case absla::LpStatus::Optimal: return int(ABSP_OK);
            case absla::LpStatus::Infeasible: return int(ABSP_INCOMPATIBLE);
            case absla::LpStatus::Unbounded: return int(ABSP_UNBOUNDED);
            default: return int(ABSP_NOT_CONVERGED);
        }
    });
}

namespace {

// The answer of the C++ solver in the form of absp_dqp, and the status.
int report_qp(const absla::QpResult& r, Int n, Int m, Int k, double* x, double* y, double* z, absp_int* iterations) {
    using Status = absla::QpResult::Status;
    const bool usable = r.status == Status::Optimal || r.status == Status::IterationLimit;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (Int j = 0; j < n; ++j) x[j] = usable ? r.x[j] : nan;
    if (y)
        for (Int i = 0; i < m; ++i) y[i] = usable ? 0.0 - r.lambda[i] : nan;   // 0 - 0 is +0, -0 is not
    if (z)
        for (Int i = 0; i < k; ++i) z[i] = usable ? r.lambda[m + i] : nan;
    if (iterations) *iterations = Int(r.iterations);
    switch (r.status) {
        case Status::Infeasible: return int(ABSP_INCOMPATIBLE);
        case Status::NotPositiveDefinite: return int(ABSP_NOT_POSITIVE_DEFINITE);
        case Status::IterationLimit: return int(ABSP_NOT_CONVERGED);
        default: break;
    }
    // Data near the limits of double precision can overflow on the way: comparisons with NaN are
    // false, and the solver would take that for "no constraint is violated".
    return all_finite(r.x) && all_finite(r.lambda) ? int(ABSP_OK) : int(ABSP_NOT_CONVERGED);
}

}  // namespace

// The C++ solver has the problem in the form  1/2 x'G x + h'x,  a_i'x = b_i (first rows), a_i'x >= b_i.
// So h = -g, and the rows C x <= d enter as -C x >= -d.  Its multipliers satisfy G x + h = (rows)' lambda,
// that is  G x + A'(-lambda_A) + C' lambda_C = g:  only the sign of those of the equations changes.
int absp_dqp(absp_int n, absp_int m, absp_int k, const double* G, absp_int ldg, const double* g, const double* A,
             absp_int lda, const double* b, const double* C, absp_int ldc, const double* d, double tol,
             double dep_tol, absp_int max_iter, double* x, double* y, double* z, absp_int* iterations) {
    return guarded([&] {
        check_constraints(n, m, k, A, lda, b, C, ldc, d, 7);
        require(!std::isnan(tol), 13, "tol is NaN");
        require(!std::isnan(dep_tol), 14, "dep_tol is NaN");
        check_ld(ldg, n, 5, "ldg must be >= max(1,n)");
        check_input(G, n, n, ldg, 4, "G is NULL or contains NaN or infinity");
        check_input(g, n, 1, n, 6, "g is NULL or contains NaN or infinity");
        check_output(x, n, 1, 16, "x is NULL");

        const absla::LinearConstraints rows = constraint_rows(n, m, k, A, lda, b, C, ldc, d);
        absla::Vector h(static_cast<std::size_t>(n));
        for (Int j = 0; j < n; ++j) h[j] = -g[j];
        absla::QpOptions opt;
        if (tol > 0) opt.tol = tol;
        opt.dep_tol = one_by_one_tol(dep_tol);
        if (max_iter > 0) opt.max_iter = static_cast<std::size_t>(max_iter);
        const absla::QpResult r = absla::solve_qp(to_rows(n, n, G, ldg), h, rows, opt);

        return report_qp(r, n, m, k, x, y, z, iterations);
    });
}

struct absp_dqp_sequence {
    Int n = 0, m = 0, k = 0;
    std::unique_ptr<absla::QpSequence> programs;       // it can be used also after an interrupted call
};

int absp_dqp_create(absp_int n, absp_int m, absp_int k, const double* G, absp_int ldg, const double* A, absp_int lda,
                    const double* C, absp_int ldc, double tol, double dep_tol, absp_int max_iter,
                    absp_dqp_sequence** sequence) {
    return guarded([&] {
        require(n >= 0, 1, "n must be >= 0");
        require(m >= 0, 2, "m must be >= 0");
        require(k >= 0, 3, "k must be >= 0");
        require(sequence != nullptr, 13, "sequence is NULL");
        *sequence = nullptr;
        check_ld(ldg, n, 5, "ldg must be >= max(1,n)");
        check_ld(lda, m, 7, "lda must be >= max(1,m)");
        check_ld(ldc, k, 9, "ldc must be >= max(1,k)");
        check_input(G, n, n, ldg, 4, "G is NULL or contains NaN or infinity");
        check_input(A, m, n, lda, 6, "A is NULL or contains NaN or infinity");
        check_input(C, k, n, ldc, 8, "C is NULL or contains NaN or infinity");
        require(!std::isnan(tol), 10, "tol is NaN");
        require(!std::isnan(dep_tol), 11, "dep_tol is NaN");
        const absla::Vector zero(static_cast<std::size_t>(std::max(m, k)), 0.0);     // b and d come later
        auto s = std::make_unique<absp_dqp_sequence>();
        s->n = n, s->m = m, s->k = k;
        absla::QpOptions opt;
        if (tol > 0) opt.tol = tol;
        opt.dep_tol = one_by_one_tol(dep_tol);
        if (max_iter > 0) opt.max_iter = static_cast<std::size_t>(max_iter);
        try {
            s->programs = std::make_unique<absla::QpSequence>(
                to_rows(n, n, G, ldg), constraint_rows(n, m, k, A, lda, zero.data(), C, ldc, zero.data()), opt);
        } catch (const std::domain_error&) {
            return int(ABSP_NOT_POSITIVE_DEFINITE);
        }
        *sequence = s.release();
        return int(ABSP_OK);
    });
}

int absp_dqp_next(absp_dqp_sequence* sequence, const double* g, const double* b, const double* d, double* x, double* y,
                  double* z, absp_int* iterations) {
    return guarded([&] {
        require(sequence != nullptr, 1, "sequence is NULL");
        const Int n = sequence->n, m = sequence->m, k = sequence->k;
        check_input(g, n, 1, n, 2, "g is NULL or contains NaN or infinity");
        check_input(b, m, 1, m, 3, "b is NULL or contains NaN or infinity");
        check_input(d, k, 1, k, 4, "d is NULL or contains NaN or infinity");
        check_output(x, n, 1, 5, "x is NULL");
        absla::Vector h(static_cast<std::size_t>(n)), rhs(static_cast<std::size_t>(m + k));
        for (Int j = 0; j < n; ++j) h[j] = -g[j];
        for (Int i = 0; i < m; ++i) rhs[i] = b[i];
        for (Int i = 0; i < k; ++i) rhs[m + i] = -d[i];
        return report_qp(sequence->programs->solve(h, rhs), n, m, k, x, y, z, iterations);
    });
}

void absp_dqp_free(absp_dqp_sequence* sequence) { delete sequence; }

int absp_dfeasible(absp_int n, absp_int m, absp_int k, const double* A, absp_int lda, const double* b,
                   const double* C, absp_int ldc, const double* d, double tol, double dep_tol, absp_int max_iter,
                   double* x, double* y, double* z, double* violation) {
    return guarded([&] {
        check_constraints(n, m, k, A, lda, b, C, ldc, d, 4);
        require(!std::isnan(tol), 10, "tol is NaN");
        require(!std::isnan(dep_tol), 11, "dep_tol is NaN");
        check_output(x, n, 1, 13, "x is NULL");
        absla::InequalityOptions opt;
        if (tol > 0) opt.tol = tol;
        opt.dep_tol = one_by_one_tol(dep_tol);
        if (max_iter > 0) opt.max_steps = static_cast<std::size_t>(max_iter);
        const absla::InequalityResult r = absla::solve_linear_inequalities(
            to_rows(m, n, A, lda), absla::Vector(b, b + m), to_rows(k, n, C, ldc), absla::Vector(d, d + k), opt);

        using Status = absla::InequalityResult::Status;
        const bool proof = r.status == Status::Infeasible;
        std::copy(r.x.begin(), r.x.end(), x);
        if (y)
            for (Int i = 0; i < m; ++i) y[i] = proof ? r.y[i] : 0.0;
        if (z)
            for (Int i = 0; i < k; ++i) z[i] = proof ? r.lambda[i] : 0.0;
        if (violation) *violation = r.violation;
        if (proof) return int(ABSP_INCOMPATIBLE);
        return r.status == Status::Feasible && all_finite(r.x) ? int(ABSP_OK) : int(ABSP_NOT_CONVERGED);
    });
}

int absp_dstochastic(int kind, absp_int m, absp_int n, const double* A, absp_int lda, const double* b_mean,
                     const double* b_cov, absp_int ldb_cov, const double* x1_mean, const double* x1_cov,
                     absp_int ldx1_cov, double dep_tol, double res_tol, double sd_tol, double* x, double* x_cov,
                     absp_int ldx_cov, double* G, absp_int ldg, absp_int* rank) {
    return guarded([&]() -> int {
        require(kind == ABSP_STOCH_MIN_VARIANCE || kind == ABSP_STOCH_CONDITIONAL, 1, "unknown kind");
        require(m >= 0, 2, "m must be >= 0");
        require(n >= 0, 3, "n must be >= 0");
        check_ld(lda, m, 5, "lda must be >= max(1,m)");
        check_input(A, m, n, lda, 4, "A is NULL or contains NaN or infinity");
        check_input(b_mean, m, 1, m, 6, "b_mean is NULL or contains NaN or infinity");
        const absla::Matrix S = covariance(b_cov, m, ldb_cov, 7, "b_cov is not a covariance matrix");
        if (x1_mean != nullptr) check_input(x1_mean, n, 1, n, 9, "x1_mean contains NaN or infinity");
        absla::Matrix C1 = covariance(x1_cov, n, ldx1_cov, 10, "x1_cov is not a covariance matrix");
        require(kind != ABSP_STOCH_CONDITIONAL || x1_cov != nullptr || n == 0, 10, "x1_cov is required here");
        require(!std::isnan(dep_tol), 12, "dep_tol is NaN");
        require(!std::isnan(res_tol), 13, "res_tol is NaN");
        require(!std::isnan(sd_tol), 14, "sd_tol is NaN");
        check_output(x, n, 1, 15, "x is NULL");
        if (x_cov != nullptr) check_ld(ldx_cov, n, 17, "ldx_cov must be >= max(1,n)");
        if (G != nullptr) check_ld(ldg, n, 19, "ldg must be >= max(1,n)");

        absla::StochasticOptions opt;
        // Below about 1e-14 the new part of an equation is a rounding error, and the method stops because it cannot divide
        // by it (usable_denominator in absla/matrix.hpp): such an equation is dependent, also for a caller who asks for
        // dep_tol = 0.  With H_1 = x1_cov the limit grows with the norm of H_1, at most n.
        const double smallest_tol = 2e-14 * double(kind == ABSP_STOCH_CONDITIONAL ? std::max<Int>(n, 1) : 1);
        opt.abs.dep_tol = std::max(one_by_one_tol(dep_tol), smallest_tol);
        if (res_tol >= 0) opt.abs.res_tol = res_tol;
        if (sd_tol >= 0) opt.sd_tol = sd_tol;
        absla::Parameters method = absla::params::huang();
        if (kind == ABSP_STOCH_CONDITIONAL && n > 0) {
            // Weighted Huang with H_1 = x1_cov.  The iterates do not change when H_1 is multiplied by a
            // number: scale it to 1, so that the dependence test does not depend on the units of x.
            double largest = 0;
            for (double t : C1.data) largest = std::max(largest, std::fabs(t));
            absla::Matrix H1 = C1;
            if (largest > 0)
                for (double& t : H1.data) t /= largest;
            method = absla::params::weighted_huang(H1);
        } else {
            opt.abs.reprojections = 1;       // modified Huang
        }
        // Each equation is multiplied by the power of 2 that brings its row close to norm 1.  Nothing changes in
        // the solution, but the squares computed by the method cannot overflow.  G is multiplied back below.
        absla::Matrix rows = to_rows(m, n, A, lda);
        absla::NormalLaw eta{absla::Vector(b_mean, b_mean + m), S};
        absla::Vector f(static_cast<std::size_t>(m));
        std::vector<int> power(f.size());                  // f[i] = 2^power[i]
        for (Int i = 0; i < m; ++i) {
            double largest = 0;                            // the norm of a row of finite numbers can overflow, its entries not
            for (Int j = 0; j < n; ++j) largest = std::max(largest, std::fabs(rows(i, j)));
            f[i] = absla::detail::scale_to_one(largest);
            power[i] = std::ilogb(f[i]);
            for (Int j = 0; j < n; ++j) rows(i, j) *= f[i];
            eta.mean[i] *= f[i];
        }
        // One multiplication by f[i] f[j]: two in sequence could overflow or vanish on one side of the diagonal only.  The upper
        // triangle is a copy, because a small asymmetry, accepted by covariance(), could become large when it is scaled.
        // The product itself can overflow.  Then all the variances, of b and of x1, are divided by 2^shift, which changes
        // neither x nor G nor the tests of the redundant equations, and x_cov is multiplied back at the end.
        int highest = 0;
        for (std::size_t i = 0; i < eta.cov.rows; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                if (eta.cov(i, j) != 0) highest = std::max(highest, std::ilogb(eta.cov(i, j)) + power[i] + power[j]);
        const int shift = highest > 1000 ? highest - 900 : 0;
        for (std::size_t i = 0; i < eta.cov.rows; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                eta.cov(i, j) = eta.cov(j, i) = std::ldexp(eta.cov(i, j), power[i] + power[j] - shift);
        if (shift)
            for (double& t : C1.data) t = std::ldexp(t, -shift);
        auto no_answer = [&](int status) {
            fill_nan(x, n, 1, n);
            fill_nan(x_cov, n, n, ldx_cov);
            fill_nan(G, n, m, ldg);
            return status;
        };
        absla::NormalLaw start{x1_mean ? absla::Vector(x1_mean, x1_mean + n) : absla::Vector(static_cast<std::size_t>(n)), C1};
        absla::StochasticResult r =
            absla::solve_stochastic(rows, eta, method, opt, std::move(start));

        if (rank != nullptr) *rank = static_cast<Int>(r.rank);
        if (!r.compatible) {
            no_answer(ABSP_INCOMPATIBLE);
            throw Problem{ABSP_INCOMPATIBLE, r.message};
        }
        if (r.breakdown) return no_answer(kind == ABSP_STOCH_CONDITIONAL ? ABSP_NOT_POSITIVE_DEFINITE : ABSP_NOT_CONVERGED);
        for (std::size_t j = 0; j < r.G.rows; ++j)
            for (std::size_t i = 0; i < r.G.cols; ++i) r.G(j, i) *= f[i];
        if (shift)
            for (double& t : r.law.cov.data) t = std::ldexp(t, shift);
        std::copy(r.law.mean.begin(), r.law.mean.end(), x);
        to_columns(r.law.cov, x_cov, ldx_cov);
        to_columns(r.G, G, ldg);
        return ABSP_OK;
    });
}

int absp_dstream_create(int kind, absp_int n, double dep_tol, double res_tol, absp_dstream** stream) {
    return guarded([&] {
        require(kind >= ABSP_STREAM_BASIC && kind <= ABSP_STREAM_EDITABLE, 1, "unknown kind of stream");
        require(n >= 1, 2, "n must be >= 1");
        require(!std::isnan(dep_tol), 3, "dep_tol is NaN");
        require(!std::isnan(res_tol), 4, "res_tol is NaN");
        require(stream != nullptr, 5, "stream is NULL");
        // The classes below allocate n*n numbers: refuse sizes whose square overflows.
        if (n > Int(1) << 30) throw std::bad_alloc();
        const double dep = one_by_one_tol(dep_tol), res = abspack::default_res_tol(res_tol);
        auto s = std::make_unique<absp_dstream>();
        s->n = n;
        s->editable = kind == ABSP_STREAM_EDITABLE;
        if (kind == ABSP_STREAM_MINNORM) s->min_norm = std::make_unique<absla::StreamingHuang>(std::size_t(n), dep, res);
        else s->basic = std::make_unique<absla::IncrementalLx>(std::size_t(n), dep, res, s->editable);
        if (s->editable) s->rhs.reserve(std::size_t(n));   // so that push_back in absp_dstream_add cannot fail
        *stream = s.release();
        return ABSP_OK;
    });
}

int absp_dstream_add(absp_dstream* stream, const double* a, absp_int inca, double beta, int* added) {
    return guarded([&] {
        require(stream != nullptr, 1, "stream is NULL");
        require(inca >= 1, 3, "inca must be >= 1");
        check_input(a, 1, stream->n, inca, 2, "a is NULL or contains NaN or infinity");
        require(std::isfinite(beta), 4, "beta is NaN or infinity");
        absla::Vector row(static_cast<std::size_t>(stream->n));
        for (Int j = 0; j < stream->n; ++j) row[j] = a[j * inca];
        require_whole(stream);
        Change change(stream);
        bool is_new, contradiction;
        if (stream->basic) {
            const auto s = stream->basic->add_equation(row, beta);
            is_new = s == absla::IncrementalLx::Status::Added;
            contradiction = s == absla::IncrementalLx::Status::Incompatible;
        } else {
            const auto s = stream->min_norm->add_equation(row, beta);
            is_new = s == absla::StreamingHuang::Status::Added;
            contradiction = s == absla::StreamingHuang::Status::Incompatible;
        }
        if (stream->editable && is_new) stream->rhs.push_back(beta);
        change.done();
        if (added) *added = is_new ? 1 : 0;
        return contradiction ? ABSP_INCOMPATIBLE : ABSP_OK;
    });
}

int absp_dstream_solution(const absp_dstream* stream, double* x, absp_int* rank) {
    return guarded([&] {
        require(stream != nullptr, 1, "stream is NULL");
        require(x != nullptr, 2, "x is NULL");
        require_whole(stream);
        const absla::Vector& s = stream->basic ? stream->basic->x() : stream->min_norm->x();
        std::copy(s.begin(), s.end(), x);
        if (rank) *rank = Int(stream->basic ? stream->basic->rank() : stream->min_norm->rank());
        return ABSP_OK;
    });
}

int absp_dstream_nullspace(const absp_dstream* stream, double* Z, absp_int ldz) {
    return guarded([&] {
        require(stream != nullptr, 1, "stream is NULL");
        require(Z != nullptr, 2, "Z is NULL");
        check_ld(ldz, stream->n, 3, "ldz must be >= n");
        require_whole(stream);
        const Int n = stream->n;
        if (stream->basic) {
            const absla::Matrix B = stream->basic->null_space();
            for (Int j = 0; j < Int(B.cols); ++j)
                for (Int i = 0; i < n; ++i) Z[i + j * ldz] = B(i, j);
        } else {                                       // the orthonormal vectors span the same rows
            const auto& Q = stream->min_norm->row_space_basis();
            const Int r = Int(Q.rows), ldr = std::max<Int>(1, r);
            Array R(static_cast<std::size_t>(r * n));
            for (Int i = 0; i < r; ++i)
                for (Int j = 0; j < n; ++j) R[i + j * r] = Q(i, j);
            abspack::implicit_lx(r, n, 0, R.data(), ldr, nullptr, 1, 0.0).null_space(Z, ldz);
        }
        return ABSP_OK;
    });
}

// After a removal or a change IncrementalLx moves x as little as it can, and in a long sequence x would
// grow without limit in the null space (see "long sequences of changes" in incremental.hpp).  Computing the
// basic solution again from the table costs O(k^2), less than the change itself, and removes the problem.
int absp_dstream_remove(absp_dstream* stream, absp_int i) {
    return guarded([&] {
        absla::IncrementalLx& lx = editable(stream);
        require(i >= 0 && i < Int(lx.rank()), 2, "there is no equation with this number");
        Change change(stream);
        lx.remove_equation(static_cast<std::size_t>(i));
        stream->rhs.erase(stream->rhs.begin() + static_cast<std::ptrdiff_t>(i));
        lx.solve(stream->rhs);
        change.done();
        return ABSP_OK;
    });
}

int absp_dstream_rank_one(absp_dstream* stream, const double* u, const double* v, absp_int* removed) {
    return guarded([&] {
        absla::IncrementalLx& lx = editable(stream);
        const Int k = Int(lx.rank()), n = stream->n;
        check_input(u, k, 1, k, 2, "u is NULL or contains NaN or infinity");
        check_input(v, n, 1, n, 3, "v is NULL or contains NaN or infinity");
        if (removed) *removed = -1;
        const absla::Vector uk(u, u + k), vn(v, v + n);
        Change change(stream);
        const auto r = lx.rank_one_update(uk, vn);
        if (r.status == absla::IncrementalLx::UpdateStatus::Incompatible) {
            change.done();                             // nothing was changed
            return ABSP_INCOMPATIBLE;
        }
        if (r.status == absla::IncrementalLx::UpdateStatus::RankReduced) {
            stream->rhs.erase(stream->rhs.begin() + static_cast<std::ptrdiff_t>(r.equation));
            if (removed) *removed = Int(r.equation);
        }
        lx.solve(stream->rhs);
        change.done();
        return ABSP_OK;
    });
}

int absp_dstream_set_rhs(absp_dstream* stream, const double* b) {
    return guarded([&] {
        absla::IncrementalLx& lx = editable(stream);
        const Int k = Int(lx.rank());
        check_input(b, k, 1, k, 2, "b is NULL or contains NaN or infinity");
        Change change(stream);
        stream->rhs.assign(b, b + k);
        lx.solve(stream->rhs);
        change.done();
        return ABSP_OK;
    });
}

void absp_dstream_free(absp_dstream* stream) { delete stream; }

int absp_isolve(absp_int m, absp_int n, const int64_t* A, absp_int lda, const int64_t* b, int reduction,
                absp_integers** x, absp_integers** N, absp_int* rank, absp_int* equation) {
    return guarded([&] {
        check_integer_matrix(m, n, A, lda);
        require(b != nullptr || m == 0, 5, "b is NULL");
        const absla::DiophantineOptions opt = reduction_options(reduction, 6);
        absla::DiophantineResult r = absla::solve_diophantine(integer_rows(m, n, A, lda), integer_column(b, m), opt);

        using Status = absla::DiophantineStatus;
        const bool solved = r.status == Status::Solved;
        // Both objects are built before either is handed over: if memory runs out, nothing is lost.
        std::unique_ptr<absp_integers> solution, basis;
        if (solved && x) {
            solution = make_integers(absla::IntegerMatrix(std::size_t(n), 1));
            solution->M.data = std::move(r.x);
        }
        if (solved && N) basis = make_integers(absla::transpose(r.null_space));
        if (x) *x = solution.release();
        if (N) *N = basis.release();
        if (rank) *rank = Int(r.rank);
        if (equation) *equation = solved ? -1 : Int(r.failed_row);
        if (solved) return ABSP_OK;
        const std::string row = "row " + std::to_string(r.failed_row) + " (counted from 0) ";
        if (r.status == Status::Inconsistent)
            throw Problem{ABSP_INCOMPATIBLE, "the equations are incompatible: " + row + "contradicts the previous ones"};
        throw Problem{ABSP_NO_INTEGER_SOLUTION,
                      "the equations have no integer solution: " + row + "excludes those of the previous ones"};
    });
}

int absp_ihermite(absp_int m, absp_int n, const int64_t* A, absp_int lda, int reduction, absp_integers** L,
                  absp_integers** U, absp_int* rank, absp_int* pivot_rows) {
    return guarded([&] {
        check_integer_matrix(m, n, A, lda);
        absla::HermiteForm f = absla::hermite_normal_form(integer_rows(m, n, A, lda), reduction_options(reduction, 5));
        std::unique_ptr<absp_integers> l, u;
        if (L) l = make_integers(std::move(f.L));
        if (U) u = make_integers(std::move(f.U));
        if (L) *L = l.release();
        if (U) *U = u.release();
        if (rank) *rank = Int(f.rank);
        if (pivot_rows) std::copy(f.pivot_rows.begin(), f.pivot_rows.end(), pivot_rows);
        return ABSP_OK;
    });
}

int absp_iinequalities(absp_int m, absp_int n, const int64_t* A, absp_int lda, const int64_t* b, int reduction,
                       absp_int max_points, absp_integers** X, absp_integers** M, absp_integers** N, int* complete) {
    return guarded([&] {
        check_integer_matrix(m, n, A, lda);
        require(b != nullptr || m == 0, 5, "b is NULL");
        const absla::DiophantineOptions opt = reduction_options(reduction, 6);
        require(max_points >= 1, 7, "max_points must be >= 1");
        absla::IntegerPolyhedron s;
        if (m <= n) s = absla::solve_integer_inequalities(integer_rows(m, n, A, lda), integer_column(b, m), opt);
        std::unique_ptr<absp_integers> points, steps, basis;
        bool all = false;
        if (s.full_rank) {
            all = s.cell_points <= absla::BigInt(static_cast<long long>(max_points));
            if (X) {
                std::vector<absla::IntegerVector> columns;
                if (all) {
                    s.for_each_cell_point([&](const absla::IntegerVector& x) { return columns.push_back(x), true; });
                } else {
                    columns.push_back(s.point);
                }
                absla::IntegerMatrix T(static_cast<std::size_t>(n), columns.size());
                for (std::size_t j = 0; j < columns.size(); ++j)
                    for (std::size_t i = 0; i < T.rows; ++i) T(i, j) = std::move(columns[j][i]);
                points = make_integers(std::move(T));
            }
            if (M) steps = make_integers(std::move(s.M));
            if (N) basis = make_integers(absla::transpose(s.null_space));
        }
        if (X) *X = points.release();
        if (M) *M = steps.release();
        if (N) *N = basis.release();
        if (complete) *complete = all;
        return s.full_rank ? ABSP_OK : ABSP_DEPENDENT_ROWS;
    });
}

int absp_ilp(absp_int m, absp_int n, const int64_t* c, const int64_t* A, absp_int lda, const int64_t* b, absp_int max_steps,
             absp_integers** x, absp_integers** value, absp_integers** ray, absp_integers** bound) {
    return guarded([&] {
        require(m >= 0, 1, "m must be >= 0");
        require(n >= 0, 2, "n must be >= 0");
        require(c != nullptr || n == 0, 3, "c is NULL");
        require(A != nullptr || m == 0 || n == 0, 4, "A is NULL");
        check_ld(lda, m, 5, "lda must be >= max(1,m)");
        require(b != nullptr || m == 0, 6, "b is NULL");
        using Status = absla::IntegerLpStatus;
        absla::IntegerLpResult r;
        if (m <= n) {
            absla::IntegerVector minus = integer_column(c, n);          // the core maximises
            for (absla::BigInt& t : minus) t = -t;
            absla::IntegerLpOptions opt;
            if (max_steps > 0) {
                opt.max_nodes = max_steps;
                // The table takes two steps per element and inequality.
                opt.max_group = std::min<std::int64_t>(opt.max_group, max_steps / std::max<Int>(1, 2 * m));
            }
            r = absla::solve_integer_lp(minus, integer_rows(m, n, A, lda), integer_column(b, m), opt);
        }
        const bool found = r.status != Status::RankDeficient, unbounded = r.status == Status::Unbounded;
        const auto column = [](absla::IntegerVector v) {
            absla::IntegerMatrix C(v.size(), 1);
            C.data = std::move(v);
            return make_integers(std::move(C));
        };
        std::unique_ptr<absp_integers> point, best, direction, limit;
        if (found && x) point = column(std::move(r.x));
        if (found && value) best = column({-r.value});
        if (unbounded && ray) direction = column(std::move(r.ray));
        if (found && !unbounded && bound) limit = column({-r.bound});
        if (x) *x = point.release();
        if (value) *value = best.release();
        if (ray) *ray = direction.release();
        if (bound) *bound = limit.release();
        switch (r.status) {
            case Status::Optimal: return ABSP_OK;
            case Status::Unbounded: return ABSP_UNBOUNDED;
            case Status::RankDeficient: return ABSP_DEPENDENT_ROWS;
            default: throw Problem{ABSP_NOT_CONVERGED, "max_steps reached: x satisfies the inequalities but may not be optimal"};
        }
    });
}

int absp_integers_size(const absp_integers* M, absp_int* rows, absp_int* columns) {
    return guarded([&] {
        require(M != nullptr, 1, "M is NULL");
        if (rows) *rows = Int(M->M.rows);
        if (columns) *columns = Int(M->M.cols);
        return ABSP_OK;
    });
}

int absp_integers_get(const absp_integers* M, int64_t* V, absp_int ldv) {
    return guarded([&] {
        require(M != nullptr, 1, "M is NULL");
        const Int m = Int(M->M.rows), n = Int(M->M.cols);
        require(V != nullptr || m == 0 || n == 0, 2, "V is NULL");
        check_ld(ldv, m, 3, "ldv must be >= max(1,rows)");
        for (const absla::BigInt& t : M->M.data)
            if (!t.fits_int64()) return ABSP_TOO_LARGE;
        for (Int j = 0; j < n; ++j)
            for (Int i = 0; i < m; ++i) V[i + j * ldv] = static_cast<int64_t>(M->M(i, j).to_int64());
        return ABSP_OK;
    });
}

int absp_integers_text(const absp_integers* M, absp_int i, absp_int j, char* text, absp_int size, absp_int* length) {
    return guarded([&] {
        require(M != nullptr, 1, "M is NULL");
        require(i >= 0 && i < Int(M->M.rows), 2, "there is no such row");
        require(j >= 0 && j < Int(M->M.cols), 3, "there is no such column");
        const std::string digits = M->M(i, j).to_string();
        if (length) *length = Int(digits.size());
        if (text) {
            require(size > Int(digits.size()), 5, "size must be at least the length of the number plus 1");
            std::memcpy(text, digits.c_str(), digits.size() + 1);
        }
        return ABSP_OK;
    });
}

void absp_integers_free(absp_integers* M) { delete M; }

}  // extern "C"
