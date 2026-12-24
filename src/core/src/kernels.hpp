// kernels.hpp - blocked, column-major versions of the two main ABS algorithms (internal to the library).
//
//   implicit LX      absla/implicit_lx.hpp and blocked_lx.hpp explain the algorithm
//   modified Huang   absla/block_huang.hpp and least_squares.hpp explain the algorithm
//
// The header-only library stores matrices by rows and has no dependencies, because it is meant to be
// read.  Here the SAME algorithms are arranged so that almost all the arithmetic is done by matrix
// products (blas.hpp).  tests/test_kernels.cpp compares the two implementations.
//
// T is float, double, std::complex<float> or std::complex<double> (scalar.hpp); kernels.cpp compiles the four versions.
// Tolerances and norms are always double.  For complex numbers read A^H instead of A^T in what concerns Huang.
#pragma once
#include <algorithm>
#include <vector>

#include "blas.hpp"
#include "scalar.hpp"

namespace abspack {

using Array = std::vector<double>;

// Replaces a negative dep_tol / res_tol by its default for numbers of type T (see abspack.h).
template <class T = double> double default_lx_tol(double tol, Int m, Int n) {
    return tol >= 0 ? tol : Precision<Real<T>>::lx_tol(std::min(m, n));
}
template <class T = double> double default_huang_tol(double tol) { return tol >= 0 ? tol : Precision<Real<T>>::huang_tol(); }
template <class T = double> double default_res_tol(double tol) { return tol >= 0 ? tol : Precision<Real<T>>::res_tol; }

// ---------------------------------------------------------------------------------------------
// Implicit LX applied to  A X = B.
//
// `order` lists the unknowns: first the `rank` pivot unknowns in the order in which they were chosen,
// then the free ones.  W is the transposed compact Abaffian: for a free unknown at position q >= rank,
//        z = e_{order[q]} + sum_{t < rank} W(t,q) e_{order[t]}
// is a null vector of A.  The right-hand sides are carried as nrhs extra columns, at positions
// n .. n+nrhs-1: since  A x - b = 0  reads  [A, -b] (x, 1)^T = 0, the same formula with the "unknown" 1
// gives the solution, x_{order[t]} = W(t, n + column).  The ABS step for x is then nothing but the
// update of one more column of W, and several right-hand sides cost one run.
// ---------------------------------------------------------------------------------------------
template <class T>
struct LxOf {
    Int m = 0, n = 0, nrhs = 0, rank = 0, ldw = 1;
    std::vector<Int> order;            // unknowns, pivots first
    std::vector<Int> rows;             // independent equations, in the order of the pivots
    std::vector<Int> dependent_rows;   // equations that depend on the previous ones
    std::vector<T> W;                           // ldw x (n + nrhs)

    void solution(T* X, Int ldx) const;      // n x nrhs
    void null_space(T* Z, Int ldz) const;    // n x (n - rank), columns by increasing free unknown
};
using Lx = LxOf<double>;
// noise (optional, one number per equation): the rounding error already present in the rows of A, when A is itself
// the result of a computation.  An equation whose new part is not larger than its noise counts as dependent.
// adaptive: before an equation is discarded because of dep_tol, repeat the comparison with the unknowns measured in
// comparable units (kernels.cpp, "A SECOND OPINION").  Only for T = double; the other types ignore it.
template <class T>
LxOf<T> implicit_lx(Int m, Int n, Int nrhs, const T* A, Int lda, const Same<T>* B, Int ldb, double dep_tol,
                    const double* noise = nullptr, bool adaptive = false);

// ---------------------------------------------------------------------------------------------
// Modified Huang on the COLUMNS of V (p x q):  V = Q R  with Q orthonormal (p x rank) and R (rank x q)
// "staircase" upper triangular.  A column that depends on the previous ones adds nothing to Q.
//   * V = A^T : the columns are the equations, I - Q Q^T is the final Abaffian -> minimum norm;
//   * V = A   : Gram-Schmidt on the columns, Algorithm 5 of Spedicato-Bodon 1993 -> least squares.
// ---------------------------------------------------------------------------------------------
template <class T>
struct HuangOf {
    Int p = 0, q = 0, rank = 0, ldr = 1;
    std::vector<T> Q, R;                        // Q: p x rank (ld p),  R: ldr x q
    std::vector<Int> columns;          // columns[t] = column of V that produced the t-th vector of Q
    std::vector<Int> dependent;        // the other columns
};
using Huang = HuangOf<double>;
template <class T>
HuangOf<T> huang_factor(Int p, Int q, const T* V, Int ldv, double dep_tol);

// Minimum-norm solution of A X = B from the factors of V = A^T.
template <class T>
void huang_min_norm(const HuangOf<T>& f, Int nrhs, const T* B, Int ldb, T* X, Int ldx);

// Minimum-norm least-squares solution of A X ~ B; returns the rank.
template <class T>
Int least_squares(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B, Int ldb,
                  double dep_tol, T* X, Int ldx);

// Full rank only: the solution of A X ~ B in the least-squares sense (of minimum norm if m < n), refined with
// residuals in twice the working precision; absla/iterative_refinement.hpp explains the method.
// Double precision only.
//   rank < min(m, n): nothing is computed.  Otherwise, for each right-hand side: converged[c], and change[c] = the
//   first relative correction, an estimate of the error of the solution before refinement.
struct Refined {
    Int rank = 0;
    std::vector<char> converged;
    Array change;
};
Refined least_squares_refined(Int m, Int n, Int nrhs, const double* A, Int lda, const double* B, Int ldb,
                              double dep_tol, double* X, Int ldx);

// True if the listed (dependent) equations hold, |a_i x - b_i| <= res_tol (|b_i| + ||a_i|| ||x||).
template <class T>
bool compatible(const std::vector<Int>& rows, Int n, Int nrhs, const T* A, Int lda, const T* B,
                Int ldb, const T* X, Int ldx, double res_tol);

// Transposed (complex: conjugate transposed) copy of the m x n matrix A (n x m, leading dimension n).
template <class T>
std::vector<T> transposed(Int m, Int n, const T* A, Int lda);

}  // namespace abspack
