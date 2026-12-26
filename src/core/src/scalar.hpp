// scalar.hpp - what the kernels need to know about the four types of number: float, double and the complex numbers made
// of them.  Private to the library.
//
// COMPLEX NUMBERS.  The formulas of the ABS methods stay the same, with one care.  Where a product comes from an equation
// a^T z (implicit LX) nothing is conjugated.  Where it is an inner product, that is a projection (Huang), it is y^H z.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "absla/level2.hpp"

namespace abspack {

using Int = std::int64_t;

template <class T> struct Scalar { using Real = T; static constexpr bool is_complex = false; };
template <class R> struct Scalar<std::complex<R>> { using Real = R; static constexpr bool is_complex = true; };
template <class T> using Real = typename Scalar<T>::Real;
// A parameter of type Same<T> takes no part in the deduction of T, so that NULL can be passed.
template <class T> struct SameType { using type = T; };
template <class T> using Same = typename SameType<T>::type;

// The tolerances that depend on the precision; kernels.cpp and docs/ROBUSTNESS.md explain them.
template <class R> struct Precision;
template <> struct Precision<double> {
    static constexpr double res_tol = 1e-8;
    static double lx_tol(Int) { return 1e-11; }
    static double huang_tol() { return 1e-11; }
    // The second opinion and the certificate of implicit LX, kernels.cpp.
    static constexpr double rounding_tol = 2.2e-10, data_noise = 1e-15, certain_lx = 1e-9, certificate_tol = 2e-15;
    static constexpr double defer_lx[] = {0.3, 0.1, 1e-2, 1e-4, 1e-6, 0.0};   // 0: the last time only dep_tol counts
    static constexpr double defer_huang[] = {1e-2, 1e-4, 1e-6, 0.0};
    // Huang: a basis whose smallest singular value (columns of norm 1) is below this is chosen again with pivoting.
    // The first limit when some vector was left out, the second when none was.
    static constexpr double suspect_dependent = 1e-3, suspect_full = 1e-7;
    static constexpr double loss = 5e-15, unit = 2e-16;
    static constexpr double tiny = 1e-300;             // stands for a norm equal to zero
};
template <> struct Precision<float> {
    static constexpr double res_tol = 1e-3;
    // The noise of implicit LX grows with the number of steps; Huang repeats its projections and does not need this.
    static double lx_tol(Int steps) { return std::max(2e-5, 2e-6 * double(steps)); }
    static double huang_tol() { return 3e-5; }
    static constexpr double defer_lx[] = {0.3, 0.1, 1e-2, 1e-3, 0.0};
    static constexpr double defer_huang[] = {1e-1, 1e-2, 1e-3, 0.0};
    static constexpr double suspect_dependent = 3e-2, suspect_full = 1e-3;
    static constexpr double loss = 2.7e-6, unit = 1.1e-7;
    static constexpr double tiny = 1e-300;             // norms are always computed in double precision
};

// Products written out: the operator of std::complex also looks for NaN and infinity, at the price of a function call.
template <class R> R mul(R a, R b) { return a * b; }
template <class R> std::complex<R> mul(std::complex<R> a, std::complex<R> b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
template <class R> R conjugate(R a) { return a; }
template <class R> std::complex<R> conjugate(std::complex<R> a) { return {a.real(), -a.imag()}; }

// Size of a number for the choice of the pivot.  For complex numbers |re| + |im|, as in LAPACK: no square root, and at
// most sqrt(2) times the modulus.
template <class R> double size1(R a) { return std::fabs(a); }
template <class R> double size1(std::complex<R> a) { return std::fabs(double(a.real())) + std::fabs(double(a.imag())); }
template <class R> bool finite(R a) { return std::isfinite(a); }
template <class R> bool finite(std::complex<R> a) { return std::isfinite(a.real()) && std::isfinite(a.imag()); }
// |a|^2 in double precision.
template <class R> double square(R a) { return double(a) * double(a); }
template <class R> double square(std::complex<R> a) { return square(a.real()) + square(a.imag()); }

// a / d, where the norm d may be too large or too small for the type of a.
inline double divide(double a, double d) { return a / d; }
inline float divide(float a, double d) { return static_cast<float>(a / d); }
template <class R> std::complex<R> divide(std::complex<R> a, double d) { return {divide(a.real(), d), divide(a.imag(), d)}; }

// sum a_i b_i, with no conjugate.  Eight partial sums, see absla/level2.hpp.
inline double dot(const double* a, const double* b, Int n) { return absla::detail::dot_unrolled(a, b, static_cast<std::size_t>(n)); }
inline float dot(const float* a, const float* b, Int n) {
    float s[16] = {}, rest = 0;
    Int j = 0;
    for (; j + 16 <= n; j += 16)
        for (Int l = 0; l < 16; ++l) s[l] += a[j + l] * b[j + l];
    for (; j < n; ++j) rest += a[j] * b[j];
    for (Int l = 0; l < 16; ++l) rest += s[l];
    return rest;
}
// Complex: the four real sums; `sign` is -1 for conj(a_i) b_i.
template <class R> std::complex<R> complex_dot(const std::complex<R>* a, const std::complex<R>* b, Int n, R sign) {
    const R *x = reinterpret_cast<const R*>(a), *y = reinterpret_cast<const R*>(b);   // re, im, re, im ... by the C++ standard
    R rr[4] = {}, ii[4] = {}, ri[4] = {}, ir[4] = {};
    Int j = 0;
    const auto step = [&](Int l) {
        const Int p = 2 * (j + l);
        rr[l] += x[p] * y[p], ii[l] += x[p + 1] * y[p + 1], ri[l] += x[p] * y[p + 1], ir[l] += x[p + 1] * y[p];
    };
    for (; j + 4 <= n; j += 4)
        for (Int l = 0; l < 4; ++l) step(l);
    for (; j < n; ++j) step(0);
    const auto total = [](const R* s) { return (s[0] + s[1]) + (s[2] + s[3]); };
    return {total(rr) - sign * total(ii), total(ri) + sign * total(ir)};
}
template <class R> std::complex<R> dot(const std::complex<R>* a, const std::complex<R>* b, Int n) { return complex_dot(a, b, n, R(1)); }
// a^H b
template <class R> R inner(const R* a, const R* b, Int n) { return dot(a, b, n); }
template <class R> std::complex<R> inner(const std::complex<R>* a, const std::complex<R>* b, Int n) { return complex_dot(a, b, n, R(-1)); }

// The two halves of a projection:  c <- c + Q^H y  and  y <- y - Q c,  Q p x k by columns.
template <class T> void project_coefficients(const T* Q, Int p, Int k, Int ldq, const T* y, T* c) {
    if constexpr (std::is_same_v<T, double>)
        absla::detail::add_product(1.0, Q, std::size_t(k), std::size_t(p), std::size_t(ldq), y, c);
    else
        for (Int t = 0; t < k; ++t) c[t] += inner(Q + t * ldq, y, p);
}
template <class T> void project_subtract(const T* Q, Int p, Int k, Int ldq, const T* c, T* y) {
    if constexpr (std::is_same_v<T, double>) {
        absla::detail::add_product_T(-1.0, Q, std::size_t(k), std::size_t(p), std::size_t(ldq), c, y);
    } else {
        for (Int t = 0; t < k; ++t) {
            const T* q = Q + t * ldq;
            const T f = c[t];
            for (Int i = 0; i < p; ++i) y[i] -= mul(q[i], f);
        }
    }
}

}  // namespace abspack
