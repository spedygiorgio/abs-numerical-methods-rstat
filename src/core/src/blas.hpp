// blas.hpp - the single BLAS operation used by the compiled library: the matrix product.
//
// All the heavy work of kernels.cpp is written as matrix products, so this is the only place where
// speed depends on the machine.  With ABSPACK_HAVE_BLAS the product is done by an external BLAS
// (OpenBLAS, MKL, Accelerate, ...), otherwise by a small portable routine.
#pragma once
#include <cstdint>

namespace abspack {

using Int = std::int64_t;

// C <- alpha op(A) B + beta C,   op(A) = A or A^T, op(A) m x k, B k x n, C m x n, column-major.
// With beta = 0 the old content of C is ignored (it may be uninitialised).
void gemm(bool transpose_a, Int m, Int n, Int k, double alpha, const double* A, Int lda,
          const double* B, Int ldb, double beta, double* C, Int ldc);

const char* blas_name();

}  // namespace abspack
