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
inline void check_input(const double* A, Int m, Int n, Int lda, int position, const char* what) {
    if (m == 0 || n == 0) return;
    require(A != nullptr, position, what);
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) require(std::isfinite(A[i + j * lda]), position, what);
}
inline void check_output(const double* A, Int m, Int n, int position, const char* what) {
    require(A != nullptr || m == 0 || n == 0, position, what);
}
inline void check_ld(Int ld, Int rows, int position, const char* what) {
    require(ld >= std::max<Int>(1, rows), position, what);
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
