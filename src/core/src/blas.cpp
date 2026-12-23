// blas.cpp - see blas.hpp.
#include "blas.hpp"

#include "absla/level2.hpp"
#include "scalar.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <vector>

#ifdef ABSPACK_HAVE_BLAS
// Fortran symbol of the standard ("LP64", 32-bit integer) BLAS.  The two final arguments are the
// lengths of the character arguments, which Fortran compilers pass at the end of the list.
// Complex numbers are passed by address, as pairs (real, imaginary): std::complex has that form.
#define ABSPACK_DECLARE_GEMM(name, T)                                                                             \
    extern "C" void name(const char* transa, const char* transb, const int* m, const int* n, const int* k,        \
                         const T* alpha, const T* a, const int* lda, const T* b, const int* ldb, const T* beta,   \
                         T* c, const int* ldc, std::size_t, std::size_t);
ABSPACK_DECLARE_GEMM(sgemm_, float)
ABSPACK_DECLARE_GEMM(dgemm_, double)
ABSPACK_DECLARE_GEMM(cgemm_, std::complex<float>)
ABSPACK_DECLARE_GEMM(zgemm_, std::complex<double>)
#undef ABSPACK_DECLARE_GEMM
extern "C" void dgemv_(const char* trans, const int* m, const int* n, const double* alpha, const double* a, const int* lda,
                       const double* x, const int* incx, const double* beta, double* y, const int* incy, std::size_t);
extern "C" void dger_(const int* m, const int* n, const double* alpha, const double* x, const int* incx, const double* y,
                      const int* incy, double* a, const int* lda);
#endif

namespace abspack {
namespace {
#ifdef ABSPACK_HAVE_BLAS
constexpr auto blas_gemm(float) { return sgemm_; }
constexpr auto blas_gemm(double) { return dgemm_; }
constexpr auto blas_gemm(std::complex<float>) { return cgemm_; }
constexpr auto blas_gemm(std::complex<double>) { return zgemm_; }
#endif

// Portable product.  A is cut in blocks of kMc x kKc numbers, copied in contiguous memory (transposed
// if needed) so that each block stays in cache; four columns of the block are combined at a time.
template <class T>
void gemm_builtin(bool ta, Int m, Int n, Int k, T alpha, const T* A, Int lda,
                  const T* B, Int ldb, T* C, Int ldc) {
    constexpr Int kMc = 128, kKc = 128;
    std::vector<T> pack(static_cast<std::size_t>(std::min(m, kMc) * std::min(k, kKc)));
    for (Int k0 = 0; k0 < k; k0 += kKc) {
        const Int kb = std::min(kKc, k - k0);
        for (Int i0 = 0; i0 < m; i0 += kMc) {
            const Int mb = std::min(kMc, m - i0);
            for (Int l = 0; l < kb; ++l)
                for (Int i = 0; i < mb; ++i)
                    pack[l * mb + i] = ta ? conjugate(A[(k0 + l) + (i0 + i) * lda]) : A[(i0 + i) + (k0 + l) * lda];
            for (Int j = 0; j < n; ++j) {
                T* c = C + i0 + j * ldc;
                const T* b = B + k0 + j * ldb;
                Int l = 0;
                for (; l + 4 <= kb; l += 4) {
                    const T b0 = mul(alpha, b[l]), b1 = mul(alpha, b[l + 1]), b2 = mul(alpha, b[l + 2]), b3 = mul(alpha, b[l + 3]);
                    const T *p0 = &pack[l * mb], *p1 = p0 + mb, *p2 = p1 + mb, *p3 = p2 + mb;
                    for (Int i = 0; i < mb; ++i) c[i] += mul(b0, p0[i]) + mul(b1, p1[i]) + mul(b2, p2[i]) + mul(b3, p3[i]);
                }
                for (; l < kb; ++l) {
                    const T b0 = mul(alpha, b[l]);
                    const T* p0 = &pack[l * mb];
                    for (Int i = 0; i < mb; ++i) c[i] += mul(b0, p0[i]);
                }
            }
        }
    }
}

template <class T>
void product(bool ta, Int m, Int n, Int k, double alpha, const T* A, Int lda, const T* B, Int ldb,
          double beta, T* C, Int ldc) {
    if (m <= 0 || n <= 0) return;
#ifdef ABSPACK_HAVE_BLAS
    // Sizes that do not fit the 32-bit integers of the BLAS fall through to the portable routine.
    if (k > 0 && std::max({m, n, k, lda, ldb, ldc}) <= INT_MAX) {
        const char t = !ta ? 'N' : Scalar<T>::is_complex ? 'C' : 'T', no = 'N';
        const T al(static_cast<Real<T>>(alpha)), be(static_cast<Real<T>>(beta));
        const int im = int(m), in = int(n), ik = int(k), ila = int(lda), ilb = int(ldb), ilc = int(ldc);
        blas_gemm(T())(&t, &no, &im, &in, &ik, &al, A, &ila, B, &ilb, &be, C, &ilc, 1, 1);
        return;
    }
#endif
    if (beta != 1.0)
        for (Int j = 0; j < n; ++j)
            for (Int i = 0; i < m; ++i) C[i + j * ldc] = beta == 0.0 ? T() : static_cast<Real<T>>(beta) * C[i + j * ldc];
    if (k > 0) gemm_builtin(ta, m, n, k, T(static_cast<Real<T>>(alpha)), A, lda, B, ldb, C, ldc);
}

}  // namespace

void gemm(bool ta, Int m, Int n, Int k, double alpha, const float* A, Int lda, const float* B, Int ldb,
          double beta, float* C, Int ldc) { product(ta, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); }
void gemm(bool ta, Int m, Int n, Int k, double alpha, const double* A, Int lda, const double* B, Int ldb,
          double beta, double* C, Int ldc) { product(ta, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); }
void gemm(bool ta, Int m, Int n, Int k, double alpha, const std::complex<float>* A, Int lda, const std::complex<float>* B, Int ldb,
          double beta, std::complex<float>* C, Int ldc) { product(ta, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); }
void gemm(bool ta, Int m, Int n, Int k, double alpha, const std::complex<double>* A, Int lda, const std::complex<double>* B, Int ldb,
          double beta, std::complex<double>* C, Int ldc) { product(ta, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); }

const char* blas_name() {
#ifdef ABSPACK_HAVE_BLAS
    return "external BLAS";
#else
    return "built-in";
#endif
}

}  // namespace abspack

#ifdef ABSPACK_HAVE_BLAS
// The operations of absla/level2.hpp.  A block stored by rows is, for the BLAS, its transpose stored by columns:
// cols x rows with leading dimension stride.
namespace absla {
namespace external {
namespace {
bool fits(std::size_t rows, std::size_t cols, std::size_t stride) { return std::max({rows, cols, stride}) <= std::size_t(INT_MAX); }

// OpenBLAS starts its threads for blocks of about 9000 numbers, where starting them costs more than they save (up to
// twice the time for n = 100..400 on 4 threads).  Hence a block of medium size is passed in groups of rows that stay
// below that limit; from kThreads numbers on it is passed whole, and the BLAS may use its threads.
constexpr std::size_t kThreads = 300000, kPiece = 8000;
template <class Call> void in_pieces(std::size_t rows, std::size_t cols, Call call) {
    const std::size_t step = rows * cols >= kThreads ? rows : std::max<std::size_t>(1, kPiece / cols);
    for (std::size_t i = 0; i < rows; i += step) call(i, int(std::min(step, rows - i)));
}

bool gemv(char trans, double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x,
          double* y) {
    if (!fits(rows, cols, stride)) return false;
    const int m = int(cols), ld = int(stride), one = 1;
    const double keep = 1.0;
    in_pieces(rows, cols, [&](std::size_t i, int n) {        // x or y, whichever has one entry per row, advances too
        dgemv_(&trans, &m, &n, &f, A + i * stride, &ld, trans == 'N' ? x + i : x, &one, &keep, trans == 'N' ? y : y + i, &one, 1);
    });
    return true;
}
}  // namespace

bool add_product(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x, double* y) {
    return gemv('T', f, A, rows, cols, stride, x, y);
}
bool add_product_T(double f, const double* A, std::size_t rows, std::size_t cols, std::size_t stride, const double* x, double* y) {
    return gemv('N', f, A, rows, cols, stride, x, y);
}
bool add_outer(double f, const double* x, const double* y, double* A, std::size_t rows, std::size_t cols, std::size_t stride) {
    if (!fits(rows, cols, stride)) return false;
    const int m = int(cols), ld = int(stride), one = 1;
    in_pieces(rows, cols, [&](std::size_t i, int n) { dger_(&m, &n, &f, y, &one, x + i, &one, A + i * stride, &ld); });
    return true;
}

}  // namespace external
}  // namespace absla
#endif
