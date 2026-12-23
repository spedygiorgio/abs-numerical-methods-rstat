// interface.hpp - what all the functions of the C interface share: checks of the arguments, status codes and the
// text of the last error.  Private to the library; used by abspack.cpp and abspack_iterative.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "absla/matrix.hpp"
#include "absla/quadratic_programming.hpp"
#include "abspack.h"
#include "kernels.hpp"

namespace abspack::c_api {

// Text returned by absp_last_error(), one per thread (defined in abspack.cpp).
std::string& last_error();

// Thrown by the checks below, turned into the status -position by guarded().
struct BadArgument {
    int position;
    const char* what;
};

// A positive status with a message more precise than absp_status_string().
struct Problem {
    int status;
    std::string message;
};

inline void require(bool ok, int position, const char* what) {
    if (!ok) throw BadArgument{position, what};
}

// Checks an input matrix: not NULL unless empty, finite entries.
template <class T>
void check_input(const T* A, Int m, Int n, Int lda, int position, const char* what) {
    if (m == 0 || n == 0) return;
    require(A != nullptr, position, what);
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) require(finite(A[i + j * lda]), position, what);
}
template <class T>
void check_output(const T* A, Int m, Int n, int position, const char* what) {
    require(A != nullptr || m == 0 || n == 0, position, what);
}
inline void check_ld(Int ld, Int rows, int position, const char* what) {
    require(ld >= std::max<Int>(1, rows), position, what);
}

// The constraints A x = b, C x <= d.  `first` is the position of A in the argument list; lda, b, C, ldc, d follow.
inline void check_constraints(Int n, Int m, Int k, const double* A, Int lda, const double* b, const double* C, Int ldc,
                              const double* d, int first) {
    require(n >= 0, 1, "n must be >= 0");
    require(m >= 0, 2, "m must be >= 0");
    require(k >= 0, 3, "k must be >= 0");
    check_ld(lda, m, first + 1, "lda must be >= max(1,m)");
    check_ld(ldc, k, first + 4, "ldc must be >= max(1,k)");
    check_input(A, m, n, lda, first, "A is NULL or contains NaN or infinity");
    check_input(b, m, 1, m, first + 2, "b is NULL or contains NaN or infinity");
    check_input(C, k, n, ldc, first + 3, "C is NULL or contains NaN or infinity");
    check_input(d, k, 1, k, first + 5, "d is NULL or contains NaN or infinity");
}

// The same constraints in the form of the core:  A x = b first, then  -C x >= -d.
inline absla::LinearConstraints constraint_rows(Int n, Int m, Int k, const double* A, Int lda, const double* b,
                                                const double* C, Int ldc, const double* d) {
    absla::LinearConstraints rows;
    rows.A = absla::Matrix(static_cast<std::size_t>(m + k), static_cast<std::size_t>(n));
    rows.b.resize(static_cast<std::size_t>(m + k));
    rows.equalities = static_cast<std::size_t>(m);
    for (Int j = 0; j < n; ++j) {
        for (Int i = 0; i < m; ++i) rows.A(i, j) = A[i + j * lda];
        for (Int i = 0; i < k; ++i) rows.A(m + i, j) = -C[i + j * ldc];
    }
    for (Int i = 0; i < m; ++i) rows.b[i] = b[i];
    for (Int i = 0; i < k; ++i) rows.b[m + i] = -d[i];
    return rows;
}

inline int report(int status) {
    last_error() = absp_status_string(status);
    return status;
}

// Runs `body` (which returns a status) and translates every exception.
template <class Body>
int guarded(Body&& body) noexcept {
    try {
        try {
            const int status = body();
            return status == ABSP_OK ? status : report(status);
        } catch (const BadArgument& e) {
            last_error() = "argument " + std::to_string(e.position) + " is invalid: " + e.what;
            return -e.position;
        } catch (const Problem& e) {
            last_error() = e.message;
            return e.status;
        } catch (const std::bad_alloc&) {
            return report(ABSP_NO_MEMORY);
        } catch (const std::length_error&) {           // a std::vector longer than max_size()
            return report(ABSP_NO_MEMORY);
        } catch (const std::exception& e) {
            last_error() = std::string("internal error: ") + e.what();
            return ABSP_INTERNAL;
        } catch (...) {
            return report(ABSP_INTERNAL);
        }
    } catch (...) {                                    // no memory left even for the message
        return ABSP_NO_MEMORY;
    }
}

// Default dependence test of the functions that take the equations in the order given: streams, random
// right-hand sides and active-set methods.  They cannot postpone an equation, as implicit_lx and huang_factor
// do (kernels.cpp), so their rounding errors are larger and the test must be less strict.
inline double one_by_one_tol(double tol) { return tol < 0 ? 1e-10 : tol; }

inline bool all_finite(const absla::Vector& v) {
    return std::all_of(v.begin(), v.end(), [](double t) { return std::isfinite(t); });
}

}  // namespace abspack::c_api
