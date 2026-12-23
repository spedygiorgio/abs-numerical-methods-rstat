/* single_precision.c - matrix products in single precision, real and complex.
 *
 * The library calls the functions sgemm and cgemm of the BLAS, which the BLAS distributed with R does not have, because R
 * has no numbers in single precision.  For the same reason this package never calls the functions of the library
 * that need them.  They must exist all the same, otherwise the package could not be loaded: here they are, simple and
 * correct, under the names given in Makevars, so that they are never confused with those of a real BLAS.
 *
 * C <- alpha op(A) B + beta C, with op(A) = A if *ta is 'N', otherwise its transpose (conjugate, for complex numbers).
 * The library never transposes B.
 */
#include <complex.h>
#include <stddef.h>

#define PRODUCT(NAME, T, CONJUGATE)                                                                                     \
    void NAME(const char *ta, const char *tb, const int *m, const int *n, const int *k, const T *alpha, const T *A,      \
              const int *lda, const T *B, const int *ldb, const T *beta, T *C, const int *ldc, size_t la, size_t lb);    \
    void NAME(const char *ta, const char *tb, const int *m, const int *n, const int *k, const T *alpha, const T *A,      \
              const int *lda, const T *B, const int *ldb, const T *beta, T *C, const int *ldc, size_t la, size_t lb) {   \
        (void)tb, (void)la, (void)lb;                                                                                    \
        for (ptrdiff_t j = 0; j < *n; ++j)                                                                               \
            for (ptrdiff_t i = 0; i < *m; ++i) {                                                                         \
                T sum = 0, *c = C + i + j * *ldc;                                                                        \
                for (ptrdiff_t l = 0; l < *k; ++l)                                                                       \
                    sum += (*ta == 'N' ? A[i + l * *lda] : CONJUGATE(A[l + i * *lda])) * B[l + j * *ldb];                \
                *c = *alpha * sum + (*beta == 0 ? 0 : *beta * *c); /* with beta = 0, C may be uninitialised */           \
            }                                                                                                            \
    }

PRODUCT(sgemm_, float, )
PRODUCT(cgemm_, float _Complex, conjf)
