// level2.hpp - the three operations of the methods that handle ONE equation at a time.
//
//      add_product      y <- y + f A x
//      add_product_T    y <- y + f A^T x
//      add_outer        A <- A + f x y^T          (a change of rank one)
//
// Adding or removing an equation costs a few of them and little else, so the speed of the active-set methods, of
// the streams and of the methods for random right-hand sides depends on these loops only.  They are written so that
// compilers can use vector instructions: several partial sums, or several rows at a time.
//
// With ABSLA_LEVEL2_EXTERNAL defined the same functions, for blocks that are not tiny, are asked to the program that
// includes this file: the compiled library does so, and passes them to the BLAS (src/blas.cpp).
//
// A block is `rows` x `cols` numbers stored by rows, each row `stride` numbers after the previous one.
#pragma once
#include <cmath>
#include <cstddef>

#ifdef ABSLA_LEVEL2_EXTERNAL
namespace absla {
namespace external {   // each returns false if it did nothing (sizes too large for the library)
bool add_product(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x, double* y);
bool add_product_T(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x, double* y);
bool add_outer(double f, const double* x, const double* y, double* A, std::size_t rows, std::size_t cols, std::size_t stride);
}  // namespace external
}  // namespace absla
#endif

namespace absla {
namespace detail {

// a^T b as eight partial sums.  In a single sum every addition waits for the previous one, and the compiler may not
// change their order; eight of them can go on together, which is some times faster on long rows.
inline double dot_unrolled(const double* a, const double* b, std::size_t n) {
    double s[8] = {};
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8)
        for (std::size_t l = 0; l < 8; ++l) s[l] += a[j + l] * b[j + l];
    double rest = 0;
    for (; j < n; ++j) rest += a[j] * b[j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + rest;
}

// Below this number of entries a call to an external library costs more than it saves (measured with OpenBLAS).
constexpr std::size_t kLevel2External = 400;

inline void add_product(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x,
                        double* y) {
#ifdef ABSLA_LEVEL2_EXTERNAL
    if (rows * cols >= kLevel2External && external::add_product(f, A, rows, cols, stride, x, y)) return;
#endif
    for (std::size_t i = 0; i < rows; ++i) y[i] += f * dot_unrolled(A + i * stride, x, cols);
}

inline void add_product_T(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x,
                          double* y) {
#ifdef ABSLA_LEVEL2_EXTERNAL
    if (rows * cols >= kLevel2External && external::add_product_T(f, A, rows, cols, stride, x, y)) return;
#endif
    std::size_t i = 0;
    for (; i + 4 <= rows; i += 4) {                          // four rows at a time: y is read and written once
        const double *a = A + i * stride, *b = a + stride, *c = b + stride, *d = c + stride;
        const double p = f * x[i], q = f * x[i + 1], r = f * x[i + 2], s = f * x[i + 3];
        for (std::size_t j = 0; j < cols; ++j) y[j] += (p * a[j] + q * b[j]) + (r * c[j] + s * d[j]);
    }
    for (; i < rows; ++i) {
        const double* a = A + i * stride;
        const double p = f * x[i];
        for (std::size_t j = 0; j < cols; ++j) y[j] += p * a[j];
    }
}

inline void add_outer(double f, const double* x, const double* y, double* A, std::size_t rows, std::size_t cols,
                      std::size_t stride) {
#ifdef ABSLA_LEVEL2_EXTERNAL
    if (rows * cols >= kLevel2External && external::add_outer(f, x, y, A, rows, cols, stride)) return;
#endif
    for (std::size_t i = 0; i < rows; ++i) {
        double* a = A + i * stride;
        const double p = f * x[i];
        for (std::size_t j = 0; j < cols; ++j) a[j] += p * y[j];
    }
}

}  // namespace detail
}  // namespace absla
