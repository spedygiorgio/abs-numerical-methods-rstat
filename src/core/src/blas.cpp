// blas.cpp - see blas.hpp.
#include "blas.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <vector>

#ifdef ABSPACK_HAVE_BLAS
// Fortran symbol of the standard ("LP64", 32-bit integer) BLAS.  The two final arguments are the
// lengths of the character arguments, which Fortran compilers pass at the end of the list.
extern "C" void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                       const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
                       const double* beta, double* c, const int* ldc, std::size_t, std::size_t);
#endif

namespace abspack {
namespace {

// Portable product.  A is cut in blocks of kMc x kKc numbers, copied in contiguous memory (transposed
// if needed) so that each block stays in cache; four columns of the block are combined at a time.
void gemm_builtin(bool ta, Int m, Int n, Int k, double alpha, const double* A, Int lda,
                  const double* B, Int ldb, double* C, Int ldc) {
    constexpr Int kMc = 128, kKc = 128;
    std::vector<double> pack(static_cast<std::size_t>(std::min(m, kMc) * std::min(k, kKc)));
    for (Int k0 = 0; k0 < k; k0 += kKc) {
        const Int kb = std::min(kKc, k - k0);
        for (Int i0 = 0; i0 < m; i0 += kMc) {
            const Int mb = std::min(kMc, m - i0);
            for (Int l = 0; l < kb; ++l)
                for (Int i = 0; i < mb; ++i)
                    pack[l * mb + i] = ta ? A[(k0 + l) + (i0 + i) * lda] : A[(i0 + i) + (k0 + l) * lda];
            for (Int j = 0; j < n; ++j) {
                double* c = C + i0 + j * ldc;
                const double* b = B + k0 + j * ldb;
                Int l = 0;
                for (; l + 4 <= kb; l += 4) {
                    const double b0 = alpha * b[l], b1 = alpha * b[l + 1], b2 = alpha * b[l + 2], b3 = alpha * b[l + 3];
                    const double *p0 = &pack[l * mb], *p1 = p0 + mb, *p2 = p1 + mb, *p3 = p2 + mb;
                    for (Int i = 0; i < mb; ++i) c[i] += b0 * p0[i] + b1 * p1[i] + b2 * p2[i] + b3 * p3[i];
                }
                for (; l < kb; ++l) {
                    const double b0 = alpha * b[l];
                    const double* p0 = &pack[l * mb];
                    for (Int i = 0; i < mb; ++i) c[i] += b0 * p0[i];
                }
            }
        }
    }
}

}  // namespace

void gemm(bool ta, Int m, Int n, Int k, double alpha, const double* A, Int lda, const double* B, Int ldb,
          double beta, double* C, Int ldc) {
    if (m <= 0 || n <= 0) return;
#ifdef ABSPACK_HAVE_BLAS
    // Sizes that do not fit the 32-bit integers of the BLAS fall through to the portable routine.
    if (k > 0 && std::max({m, n, k, lda, ldb, ldc}) <= INT_MAX) {
        const char t = ta ? 'T' : 'N', no = 'N';
        const int im = int(m), in = int(n), ik = int(k), ila = int(lda), ilb = int(ldb), ilc = int(ldc);
        dgemm_(&t, &no, &im, &in, &ik, &alpha, A, &ila, B, &ilb, &beta, C, &ilc, 1, 1);
        return;
    }
#endif
    if (beta != 1.0)
        for (Int j = 0; j < n; ++j)
            for (Int i = 0; i < m; ++i) C[i + j * ldc] = beta == 0.0 ? 0.0 : beta * C[i + j * ldc];
    if (k > 0) gemm_builtin(ta, m, n, k, alpha, A, lda, B, ldb, C, ldc);
}

const char* blas_name() {
#ifdef ABSPACK_HAVE_BLAS
    return "external BLAS";
#else
    return "built-in";
#endif
}

}  // namespace abspack
