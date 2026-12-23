// blas.hpp - the matrix product used by the compiled library.
//
// All the heavy work of kernels.cpp is written as matrix products, and those of the
// methods that take one equation at a time as the three operations of absla/level2.hpp: only here the speed depends on
// the machine.  With ABSPACK_HAVE_BLAS the product is done by an external BLAS
// (OpenBLAS, MKL, Accelerate, ...), otherwise by a small portable routine.
#pragma once
#include <complex>
#include <cstdint>

namespace abspack {

using Int = std::int64_t;

// C <- alpha op(A) B + beta C,   op(A) = A or A^T (A^H for complex numbers), op(A) m x k, B k x n, C m x n, column-major.
// With beta = 0 the old content of C is ignored (it may be uninitialised).
void gemm(bool transpose_a, Int m, Int n, Int k, double alpha, const double* A, Int lda,
          const double* B, Int ldb, double beta, double* C, Int ldc);
void gemm(bool transpose_a, Int m, Int n, Int k, double alpha, const float* A, Int lda,
          const float* B, Int ldb, double beta, float* C, Int ldc);
void gemm(bool transpose_a, Int m, Int n, Int k, double alpha, const std::complex<float>* A, Int lda,
          const std::complex<float>* B, Int ldb, double beta, std::complex<float>* C, Int ldc);
void gemm(bool transpose_a, Int m, Int n, Int k, double alpha, const std::complex<double>* A, Int lda,
          const std::complex<double>* B, Int ldb, double beta, std::complex<double>* C, Int ldc);

const char* blas_name();

}  // namespace abspack
