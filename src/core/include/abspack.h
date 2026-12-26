/* abspack.h - the stable C interface of ABSPACK 2.
 *
 * This is the ONLY header that bindings (Python, R, Julia, Fortran, ...) need.  It is plain C99, it
 * exposes no C++ type and no struct, only numbers, arrays and one opaque handle, so that it can be
 * called from any language.  Full description with examples: docs/C_API.md.
 *
 * CONVENTIONS, the same for every function
 *   Names       absp_d<operation>.  The "d" means double precision, as in LAPACK.  Since 2.2.0 linear systems, least
 *               squares and null spaces exist also with "s" (single precision), "c" (single complex), "z" (double
 *               complex): see "other types of number".
 *   Matrices    COLUMN-MAJOR as in LAPACK, Fortran, R and Julia: element (i,j), counted from 0, is
 *               A[i + j*lda], with lda >= max(1, number of rows).
 *   Integers    absp_int is always 64 bits, on every platform and with every BLAS.
 *   Exactness   the functions absp_i<operation> work on INTEGERS and are exact: no tolerance, no rounding,
 *               no overflow.
 *   Inputs      are never modified (they are const) and must not overlap the outputs.
 *   Tolerances  a NEGATIVE value means "choose for me":
 *                 dep_tol  an equation counts as dependent on the previous ones when its new part is
 *                          smaller than dep_tol times its norm.  Default 1e-11, and 1e-10 in the
 *                          functions that must take the equations in the order given (streams,
 *                          absp_dstochastic, absp_dqp, absp_dfeasible, absp_dsparse_*).  Smaller values
 *                          suit matrices known to have full rank with a condition number above 1e12;
 *                          on the others rounding errors may then be taken for new equations.
 *                          With the default, absp_dsolve and absp_dnullspace also keep an equation whose new
 *                          part is small only because of the units of the unknowns, and check the doubtful
 *                          equations again at the end (docs/ROBUSTNESS.md).
 *                          A value >= 0 is applied exactly as described above.
 *                 res_tol  a dependent equation a'x = beta counts as satisfied when
 *                          |a'x - beta| <= res_tol (|beta| + ||a|| ||x||).  Default 1e-8.
 *   Overflow    data near the limits of double precision are accepted; a solution that does not fit in
 *               a double comes out as infinity or NaN.
 *   Result      every computational function returns an int status:
 *                 = 0   success
 *                 = -i  the i-th argument (counted from 1) is invalid: wrong size, NULL, or an input
 *                       array containing NaN or infinity.  The outputs are not touched.
 *                 > 0   the computation ran, but the PROBLEM has a peculiarity (enum below)
 *                 <= -1000  the library could not do its work (enum below)
 *   Sparse      a sparse m x n matrix is given BY ROWS (CSR) with three arrays, counting from 0:
 *   matrices      row_ptr  m+1 elements: the entries of row i are those from row_ptr[i] to row_ptr[i+1] - 1
 *                 col      column of each entry, in any order inside a row
 *                 val      value of each entry; entries with the same row and column are ADDED
 *               col and val may be NULL if there are no entries.  Since 2.2.0.
 *   Callbacks   some functions call back a function of the caller, always from the calling thread, with the
 *               pointer `data` unchanged.  It returns 0, or another number to stop: the library then
 *               releases its memory and returns ABSP_STOPPED.  It must not leave with longjmp or with a
 *               C++ exception, and must not keep the pointers it receives.  It may call the library.
 *   Threads     all functions can be called from several threads at the same time; one stream handle
 *               must be used by one thread at a time.
 */
#ifndef ABSPACK_H
#define ABSPACK_H

#include <stdint.h>

#define ABSP_VERSION_MAJOR 2
#define ABSP_VERSION_MINOR 3
#define ABSP_VERSION_PATCH 0

/* ABSP_STATIC must be defined by programs that link the static library on Windows (CMake does it). */
#if defined(ABSP_STATIC)
#  define ABSP_API
#elif defined(_WIN32)
#  if defined(ABSP_BUILDING)
#    define ABSP_API __declspec(dllexport)
#  else
#    define ABSP_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__)
#  define ABSP_API __attribute__((visibility("default")))
#else
#  define ABSP_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int64_t absp_int;

/* Status codes other than "-i = invalid argument i".  The values never change; a later 2.x may add some. */
enum {
    ABSP_OK = 0,
    ABSP_INCOMPATIBLE = 1,   /* the equations contradict each other: no exact solution exists */
    ABSP_SINGULAR = 2,       /* the minimiser does not exist or is not unique (absp_dkkt) */
    ABSP_NOT_CONVERGED = 3,  /* the iteration stopped before reaching the tolerance */
    /* since 2.1.0 */
    ABSP_NOT_POSITIVE_DEFINITE = 4,  /* the matrix is not positive definite */
    ABSP_NO_INTEGER_SOLUTION = 5,    /* there are real solutions, but no integer one (absp_isolve) */
    ABSP_TOO_LARGE = 6,              /* a result does not fit in 64 bits (absp_integers_get) */
    /* since 2.2.0 */
    ABSP_STOPPED = 7,                /* a function supplied by the caller asked to stop */
    ABSP_UNBOUNDED = 8,              /* the objective decreases without limit (absp_dlp) */
    ABSP_DEPENDENT_ROWS = 9,         /* the rows of A are linearly dependent, or more than the columns (absp_ilp) */
    ABSP_NO_MEMORY = -1000,
    ABSP_INTERNAL = -1001    /* unexpected failure, please report it */
};

/* ---- information ---------------------------------------------------------------------------- */

/* Version of the library in use, as 10000*major + 100*minor + patch (20000 for 2.0.0).
 * Functions marked "since 2.1.0" exist if it is at least 20100. */
ABSP_API int absp_version(void);

/* What performs the matrix products: "external BLAS" or "built-in". */
ABSP_API const char *absp_blas(void);

/* Fixed English description of a status code. Never NULL. */
ABSP_API const char *absp_status_string(int status);

/* Details on the last status != 0 returned to the CALLING THREAD, for example the name of the invalid
 * argument.  Never NULL; valid until the next call made by the same thread. */
ABSP_API const char *absp_last_error(void);

/* ---- linear systems and least squares -------------------------------------------------------- */

/* Solve A X = B, with A m x n of ANY shape and rank, by the implicit LX algorithm.
 *   B is m x nrhs, X is n x nrhs.  When the solution is not unique X is a "basic" one, with at least
 *   n - rank zeros.  rank (may be NULL) receives the numerical rank.
 * ABSP_INCOMPATIBLE: at least one column of B has no exact solution; X then satisfies only the
 *   independent equations selected by the algorithm.  Use absp_dlstsq for a best fit. */
ABSP_API int absp_dsolve(absp_int m, absp_int n, absp_int nrhs,
                         const double *A, absp_int lda, const double *B, absp_int ldb,
                         double dep_tol, double res_tol,
                         double *X, absp_int ldx, absp_int *rank);

/* As absp_dsolve, but X is the solution of MINIMUM Euclidean norm (modified Huang algorithm). */
ABSP_API int absp_dminnorm(absp_int m, absp_int n, absp_int nrhs,
                           const double *A, absp_int lda, const double *B, absp_int ldb,
                           double dep_tol, double res_tol,
                           double *X, absp_int ldx, absp_int *rank);

/* Least squares: minimise ||A x - b|| for every column b of B; any shape, any rank.  When the
 * minimiser is not unique, the one of minimum norm is returned.
 * Here dep_tol refers to the COLUMNS of A. */
ABSP_API int absp_dlstsq(absp_int m, absp_int n, absp_int nrhs,
                         const double *A, absp_int lda, const double *B, absp_int ldb,
                         double dep_tol,
                         double *X, absp_int ldx, absp_int *rank);

/* As absp_dlstsq, for A of FULL rank, with iterative refinement (since 2.1.0).  The error of absp_dlstsq grows
 * with the condition number of A; X is here correct to about 15 digits, FOR THE NUMBERS STORED IN A AND B, up to a
 * condition number of about 1e14.  Square systems are the case m = n; if m < n, X has minimum norm.
 *   dep_tol  negative: about 1e-14, much less than elsewhere, because here A is supposed of full rank.
 *   change   (nrhs elements, may be NULL) receives the first relative correction ||d|| / ||x|| of each column:
 *            an estimate of the error of the solution without refinement.  About 1: no correct digit without it.
 * ABSP_NOT_CONVERGED: A is not of full rank (X is then the one of absp_dlstsq and change is NaN) or is too ill
 *   conditioned; X has the accuracy of an ordinary method. */
ABSP_API int absp_dlstsq_refined(absp_int m, absp_int n, absp_int nrhs,
                                 const double *A, absp_int lda, const double *B, absp_int ldb,
                                 double dep_tol,
                                 double *X, absp_int ldx, absp_int *rank, double *change);

/* Rank of A and a basis of its null space (A Z = 0).
 *   Z has room for n columns (n x n); only the first n - rank are written.  Z may be NULL to obtain
 *   the rank alone.  The basis is not orthogonal: it contains an identity matrix in the rows of the
 *   unknowns that can be chosen freely. */
ABSP_API int absp_dnullspace(absp_int m, absp_int n, const double *A, absp_int lda,
                             double dep_tol,
                             double *Z, absp_int ldz, absp_int *rank);

/* ---- other types of number (since 2.2.0) ------------------------------------------------------ */

/* The four functions absp_dsolve, absp_dminnorm, absp_dlstsq and absp_dnullspace in single precision (s), single
 * complex (c) and double complex (z).  Arguments, results and status codes are the same, with these differences.
 *   Complex numbers  are pairs (real part, imaginary part) of consecutive numbers: the layout of Fortran, of C99
 *                "double complex", of std::complex, NumPy and R, whose arrays can be passed after a cast of the pointer.  All
 *                dimensions, lda included, count complex numbers: element (i,j) starts at A[2*(i + j*lda)].
 *                Norms are sqrt(sum |x_j|^2); absp_znullspace gives A Z = 0, with nothing conjugated.
 *   Tolerances   are double for every type.  A negative one means, in single precision:
 *                  dep_tol  2e-6 min(m,n), at least 2e-5, in solve and nullspace; 3e-5 in minnorm and lstsq;
 *                  res_tol  1e-3.
 *                So a matrix with a condition number above about 1e4 may be declared rank deficient: use double precision
 *                for it.  In double complex they are those of double precision. */
ABSP_API int absp_ssolve(absp_int m, absp_int n, absp_int nrhs,
                         const float *A, absp_int lda, const float *B, absp_int ldb,
                         double dep_tol, double res_tol,
                         float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_sminnorm(absp_int m, absp_int n, absp_int nrhs,
                           const float *A, absp_int lda, const float *B, absp_int ldb,
                           double dep_tol, double res_tol,
                           float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_slstsq(absp_int m, absp_int n, absp_int nrhs,
                         const float *A, absp_int lda, const float *B, absp_int ldb,
                         double dep_tol,
                         float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_snullspace(absp_int m, absp_int n, const float *A, absp_int lda,
                             double dep_tol,
                             float *Z, absp_int ldz, absp_int *rank);
ABSP_API int absp_csolve(absp_int m, absp_int n, absp_int nrhs,
                         const float *A, absp_int lda, const float *B, absp_int ldb,
                         double dep_tol, double res_tol,
                         float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_cminnorm(absp_int m, absp_int n, absp_int nrhs,
                           const float *A, absp_int lda, const float *B, absp_int ldb,
                           double dep_tol, double res_tol,
                           float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_clstsq(absp_int m, absp_int n, absp_int nrhs,
                         const float *A, absp_int lda, const float *B, absp_int ldb,
                         double dep_tol,
                         float *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_cnullspace(absp_int m, absp_int n, const float *A, absp_int lda,
                             double dep_tol,
                             float *Z, absp_int ldz, absp_int *rank);
ABSP_API int absp_zsolve(absp_int m, absp_int n, absp_int nrhs,
                         const double *A, absp_int lda, const double *B, absp_int ldb,
                         double dep_tol, double res_tol,
                         double *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_zminnorm(absp_int m, absp_int n, absp_int nrhs,
                           const double *A, absp_int lda, const double *B, absp_int ldb,
                           double dep_tol, double res_tol,
                           double *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_zlstsq(absp_int m, absp_int n, absp_int nrhs,
                         const double *A, absp_int lda, const double *B, absp_int ldb,
                         double dep_tol,
                         double *X, absp_int ldx, absp_int *rank);
ABSP_API int absp_znullspace(absp_int m, absp_int n, const double *A, absp_int lda,
                             double dep_tol,
                             double *Z, absp_int ldz, absp_int *rank);

/* ---- optimisation --------------------------------------------------------------------------- */

/* Quadratic programming with equality constraints:
 *        minimise 1/2 p'G p - g'p   subject to   C p = c
 *   G is n x n symmetric (both triangles are read), C is k x n and may have redundant rows.
 *   p has n elements.  lambda (k elements, may be NULL) receives the multipliers, defined by
 *   G p + C' lambda = g and equal to zero on redundant constraints.  rank (may be NULL) = rank of C.
 *   If G is indefinite on the null space of C, p is a stationary point and not a minimum: this is
 *   not detected.
 * ABSP_INCOMPATIBLE: the constraints contradict each other.
 * ABSP_SINGULAR: G is singular on the null space of C.  In both cases p and lambda are not
 *   meaningful. */
ABSP_API int absp_dkkt(absp_int n, absp_int k,
                       const double *G, absp_int ldg, const double *g,
                       const double *C, absp_int ldc, const double *c,
                       double dep_tol, double res_tol,
                       double *p, double *lambda, absp_int *rank);

/* Linear programming, by a primal-dual interior point method:
 *        minimise c'x   subject to   A x = b ,  0 <= x <= u        (A is m x n, m and n >= 1)
 *   u may be NULL (no upper bounds) and may contain +infinity; its values must be positive.
 *   tol <= 0 means 1e-8 (relative infeasibility and gap); max_iter <= 0 means 100.
 *   y (m multipliers), objective and iterations may be NULL.
 * ABSP_NOT_CONVERGED: x and y are the best point found, or NaN if there is none, for example when a bound
 *   is so small with respect to the other data that it vanishes when they are scaled.  Before 2.2.0
 *   infeasible and unbounded problems ended here too.
 * ABSP_INCOMPATIBLE: no x satisfies the constraints.  y proves it: let g = A'y and s = sum of
 *   u_j max(g_j, 0) over the finite u_j; then g_j <= 0 where there is no upper bound and b'y - s = 1,
 *   while a solution x would give b'y = g'x <= s.  x is NaN, objective +infinity.
 * ABSP_UNBOUNDED: the constraints have solutions, but the objective has no minimum.  x is NOT a solution: it
 *   is the direction that proves it, with A x = 0, x >= 0, c'x = -1 and x_j = 0 where u_j is finite.
 *   y is NaN, objective -infinity. */
ABSP_API int absp_dlp(absp_int m, absp_int n,
                      const double *A, absp_int lda, const double *b,
                      const double *c, const double *u,
                      double tol, absp_int max_iter,
                      double *x, double *y, double *objective, absp_int *iterations);

/* Quadratic programming with equations AND inequalities, by a dual active-set method (Goldfarb-Idnani)
 * whose steps are updates of Xia's form of the Abaffian.  Since 2.1.0.
 *        minimise 1/2 x'G x - g'x   subject to   A x = b ,  C x <= d
 *   Note the minus sign, as in absp_dkkt.
 *   G is n x n symmetric POSITIVE DEFINITE (only its lower triangle is read); A is m x n, C is k x n;
 *   m and k may be 0.  Redundant rows are accepted, and no feasible starting point is needed.
 *   tol <= 0 means 1e-10: violation accepted, for rows scaled to norm 1, relative to |right-hand side| +
 *   max|x_j|.  So the answer does not depend on the units of the data.  dep_tol is the usual test, with default 1e-10 in this function.
 *   max_iter <= 0 means 50 + 20 (m + k + n).
 *   y (m elements) and z (k elements) receive the multipliers: G x + A'y + C'z = g, z >= 0, and
 *   z_i = 0 where C x < d.  y, z and iterations may be NULL.
 *   With G = I and g = x0 the result is the point of the feasible set nearest to x0.
 * ABSP_INCOMPATIBLE: no point satisfies the constraints (absp_dfeasible gives a proof).
 * ABSP_NOT_POSITIVE_DEFINITE: G is not positive definite.  In both cases x, y, z are set to NaN.
 * ABSP_NOT_CONVERGED: max_iter reached; x is the last point and violates some constraints. */
ABSP_API int absp_dqp(absp_int n, absp_int m, absp_int k,
                      const double *G, absp_int ldg, const double *g,
                      const double *A, absp_int lda, const double *b,
                      const double *C, absp_int ldc, const double *d,
                      double tol, double dep_tol, absp_int max_iter,
                      double *x, double *y, double *z, absp_int *iterations);

/* Quadratic programs in sequence: the same G, A and C, while g, b and d change (control, parametric studies).
 * Each program starts from the constraints active at the solution before, which saves most of the work when the
 * programs are similar.  The answers are those of absp_dqp, up to rounding.  Since 2.3.0. */
typedef struct absp_dqp_sequence absp_dqp_sequence;   /* opaque */

/* Prepare a sequence.  The arguments are those of absp_dqp; the arrays are copied.  max_iter is the limit for one
 * program.  Release *sequence with absp_dqp_free.
 * ABSP_NOT_POSITIVE_DEFINITE: G is not positive definite, and *sequence is NULL. */
ABSP_API int absp_dqp_create(absp_int n, absp_int m, absp_int k,
                             const double *G, absp_int ldg,
                             const double *A, absp_int lda,
                             const double *C, absp_int ldc,
                             double tol, double dep_tol, absp_int max_iter,
                             absp_dqp_sequence **sequence);

/* Solve the program with these g (n elements), b (m) and d (k).  x, y, z, iterations and the status are those of
 * absp_dqp; iterations counts also the constraints of the previous program that are no longer active.
 * After any status, ABSP_NO_MEMORY included, the sequence can be used for other programs. */
ABSP_API int absp_dqp_next(absp_dqp_sequence *sequence, const double *g, const double *b, const double *d,
                           double *x, double *y, double *z, absp_int *iterations);

/* Release the sequence.  NULL is accepted. */
ABSP_API void absp_dqp_free(absp_dqp_sequence *sequence);

/* A point that satisfies   A x = b ,  C x <= d ,   or a PROOF that there is none.  Since 2.1.0.
 *   A is m x n, C is k x n, of any rank; m and k may be 0.  tol, dep_tol and their defaults are those of
 *   absp_dqp.  max_iter <= 0 means 200 + 20 (k + n).
 *   violation (may be NULL) receives the largest violation at x, for rows scaled to norm 1; 0 if none.
 * ABSP_INCOMPATIBLE: no such point exists.  y (m elements) and z (k elements) prove it (Farkas):
 *        A'y + C'z = 0 ,   z >= 0 ,   b'y + d'z = -1
 *   because a solution x would give 0 = (A'y + C'z)'x <= b'y + d'z = -1.  Anyone can check these three
 *   relations without trusting this library.  y and z may be NULL; with any other status they are zero.
 * ABSP_NOT_CONVERGED: undecided, because of max_iter or of rounding errors.  x is the last point. */
ABSP_API int absp_dfeasible(absp_int n, absp_int m, absp_int k,
                            const double *A, absp_int lda, const double *b,
                            const double *C, absp_int ldc, const double *d,
                            double tol, double dep_tol, absp_int max_iter,
                            double *x, double *y, double *z, double *violation);

/* ---- random right-hand side ----------------------------------------------------------------- */

/* Which solution absp_dstochastic returns when there are many.  The values never change. */
enum {
    ABSP_STOCH_MIN_VARIANCE = 0,  /* x1 - A^+ (A x1 - b): smallest total variance (Huang) */
    ABSP_STOCH_CONDITIONAL = 1    /* the normal law N(x1_mean, x1_cov) CONDITIONED on A x = b */
};

/* A x = b  where b is a random vector with mean b_mean (m) and covariance b_cov (m x m, NULL = b is
 * constant).  Returns the law of x, which is normal if b and x1 are.  Since 2.1.0.
 *   x1 is the starting point, independent of b: mean x1_mean (n, NULL = 0) and covariance x1_cov
 *   (n x n, NULL = x1 is constant).  With ABSP_STOCH_CONDITIONAL x1 is the prior knowledge on x and
 *   x1_cov is required; it must be positive semidefinite.
 *   x (n) receives the mean of the solution, x_cov (n x n, may be NULL) its covariance, and G
 *   (n x m, may be NULL) the matrix with  x = x1 - G (A x1 - b)  for every outcome: use it to draw
 *   samples without computing again.  rank (may be NULL) = rank of A (with a singular x1_cov, of
 *   A x1_cov).
 *   sd_tol: a redundant equation is compatible only if its violation is zero with probability 1, that
 *   is, also its standard deviation is below sd_tol times the size of the terms.  Default 1e-6.
 *   Memory and time grow as n^2 and n^2 m.
 * ABSP_INCOMPATIBLE: no solution (for example dependent rows of A with independent entries of b).
 * ABSP_NOT_POSITIVE_DEFINITE: x1_cov is not positive semidefinite (only partly detected).
 * ABSP_NOT_CONVERGED: no answer, because numbers at the limits of double precision spoiled a step.
 *   In these three cases x, x_cov and G are set to NaN.
 *   dep_tol below 2e-14 (2e-14 n with ABSP_STOCH_CONDITIONAL) counts as that value: what is left of a
 *   dependent equation is of that size, and the method cannot divide by it. */
ABSP_API int absp_dstochastic(int kind, absp_int m, absp_int n, const double *A, absp_int lda,
                              const double *b_mean, const double *b_cov, absp_int ldb_cov,
                              const double *x1_mean, const double *x1_cov, absp_int ldx1_cov,
                              double dep_tol, double res_tol, double sd_tol,
                              double *x, double *x_cov, absp_int ldx_cov, double *G, absp_int ldg,
                              absp_int *rank);

/* ---- equations arriving one at a time ------------------------------------------------------- */

typedef struct absp_dstream absp_dstream;   /* opaque */

/* If one of the functions that change a stream returns ABSP_NO_MEMORY the change is incomplete: from then on every
 * function returns ABSP_NO_MEMORY for that stream, and only absp_dstream_free can be used. */

/* Which solution the stream keeps up to date.  The values never change. */
enum {
    ABSP_STREAM_BASIC = 0,    /* basic solution (implicit LX); n*n numbers of memory */
    ABSP_STREAM_MINNORM = 1,  /* minimum norm (Huang); n*rank numbers of memory */
    ABSP_STREAM_EDITABLE = 2  /* basic solution, and the equations can also be removed or changed with the
                                 three functions below; 3*n*n numbers of memory.  Since 2.1.0 */
};

/* Create a stream for n unknowns, with no equations and solution x = 0.
 * Release it with absp_dstream_free. */
ABSP_API int absp_dstream_create(int kind, absp_int n, double dep_tol, double res_tol,
                                 absp_dstream **stream);

/* Add the equation a'x = beta.  a has n elements at distance inca >= 1 (row i of a column-major
 * matrix A is a = A + i, inca = lda).  added (may be NULL) receives 1 if the equation is new and 0 if
 * the previous ones already imply it.
 * ABSP_INCOMPATIBLE: it contradicts the previous ones; it is ignored and the stream stays usable. */
ABSP_API int absp_dstream_add(absp_dstream *stream, const double *a, absp_int inca, double beta,
                              int *added);

/* Copy the current solution into x (n elements).  rank (may be NULL) = independent equations. */
ABSP_API int absp_dstream_solution(const absp_dstream *stream, double *x, absp_int *rank);

/* Basis of the null space of the equations so far; Z and ldz as in absp_dnullspace. */
ABSP_API int absp_dstream_nullspace(const absp_dstream *stream, double *Z, absp_int ldz);

/* Changing the equations of a stream created with ABSP_STREAM_EDITABLE (status -1 for the other kinds).
 * Since 2.1.0.
 *   The stream holds only the equations accepted as new (added = 1 in absp_dstream_add), numbered from 0
 *   in the order in which they arrived.  k = rank is their number.  Redundant equations are not held:
 *   if a change makes them independent again, they must be added again.
 *   Each function costs O(n k) operations and leaves x equal to the basic solution of the new equations. */

/* Remove equation i.  Those after it move back by one place. */
ABSP_API int absp_dstream_remove(absp_dstream *stream, absp_int i);

/* Change the matrix of the equations from A to A + u v', with the same right-hand sides (Amini 2004).
 *   u has k elements, one per equation held; v has n.
 *     one row changes      u = i-th column of the identity,  v = new row - old row
 *     one column changes   u = new column - old column,      v = j-th column of the identity
 *   removed (may be NULL) receives -1, or the number of an equation that has become a combination of the
 *   others and was therefore removed.
 * ABSP_INCOMPATIBLE: the new equations contradict each other; NOTHING is changed. */
ABSP_API int absp_dstream_rank_one(absp_dstream *stream, const double *u, const double *v, absp_int *removed);

/* Replace all the right-hand sides; b has k elements, one per equation held. */
ABSP_API int absp_dstream_set_rhs(absp_dstream *stream, const double *b);

/* Release the stream.  NULL is accepted. */
ABSP_API void absp_dstream_free(absp_dstream *stream);

/* ---- sparse matrices and iterative methods ---------------------------------------------------- */

/* All of this section: since 2.2.0.  How sparse matrices are given is explained at the top of the file. */

/* Choice of the pivot in absp_dsparse_solve.  The values never change. */
enum {
    ABSP_PIVOT_SPARSE = 0,   /* recommended: few non-zeros, among the pivots not too small (Markowitz) */
    ABSP_PIVOT_LARGEST = 1   /* the largest: more memory, the smallest rounding errors */
};

/* Solve A x = b, with A sparse, m x n, of ANY shape and rank, by the implicit LX algorithm.  As in
 * absp_dsolve, x is a basic solution.  The equations are taken in the order given (dep_tol: 1e-10).
 *   The memory needed is that of the null space of the equations processed so far: small for a band of
 *   equations in their natural order, up to that of a dense n x n matrix in the worst case.  For large square
 *   systems a sparse LU factorisation is much faster.
 *   The solution is checked in all the equations.  If the check fails with ABSP_PIVOT_SPARSE, the computation
 *   is repeated with ABSP_PIVOT_LARGEST.
 *   entries (may be NULL) receives the largest number of entries stored, a measure of the memory used.
 * ABSP_INCOMPATIBLE: the equations contradict each other; x is set to NaN.
 * ABSP_NOT_CONVERGED: rounding errors were too large, x does not satisfy all the equations. */
ABSP_API int absp_dsparse_solve(absp_int m, absp_int n,
                                const absp_int *row_ptr, const absp_int *col, const double *val,
                                const double *b, int pivoting, double dep_tol, double res_tol,
                                double *x, absp_int *rank, absp_int *entries);

/* Solve A x = b, with A a BORDERED BAND matrix, m x n, of any shape and rank, by the implicit LX algorithm with a moving
 * window.  Since 2.3.0.
 *        A = [ B  E ]    B band: b_ij = 0 unless i - kl <= j <= i + ku
 *            [ C    ]    E the last border_cols columns, C the last border_rows rows, both full
 * With border_rows = border_cols = 0 it is a band matrix.  B may be singular.  kl and ku may be larger than the matrix.
 *   ab, ldab    B, (m - border_rows) x (n - border_cols), as in LAPACK's dgbmv: b_ij is ab[ku + i - j + j*ldab], ldab >= kl+ku+1.
 *               The places that do not belong to B are not read.
 *   last_cols   E, (m - border_rows) x border_cols, by columns, ldc >= max(1, m - border_rows).  NULL if border_cols = 0.
 *   last_rows   C, border_rows x n, by columns, ldr >= max(1, border_rows).  The corner is here.  NULL if border_rows = 0.
 *   x, rank     as in absp_dsolve: x is a basic solution.  rank may be NULL.
 *   The equations are taken in the order given (dep_tol: 1e-10).
 * Operations: about n (kl + border) (ku + border), work memory about n (ku + border).  The matrix is not changed and no factors
 * are kept: another right-hand side needs the whole work again.
 * ABSP_INCOMPATIBLE: the equations contradict each other; x is set to NaN.
 * ABSP_NOT_CONVERGED: rounding errors were too large, x does not satisfy all the equations. */
ABSP_API int absp_dbanded_solve(absp_int m, absp_int n, absp_int kl, absp_int ku, absp_int border_rows, absp_int border_cols,
                                const double *ab, absp_int ldab, const double *last_cols, absp_int ldc,
                                const double *last_rows, absp_int ldr, const double *b,
                                double dep_tol, double res_tol, double *x, absp_int *rank);

/* Writes row i (from 0) of A into a, which has n elements: a[j] = a_ij.  Before the call the elements of the band and of the
 * border are 0, and only they are used: what is written elsewhere is ignored.  To stop, return a value other than 0. */
typedef int (*absp_drow)(absp_int i, double *a, void *data);

/* The same, with the rows of A supplied one at a time by a function and never stored, except the full ones.  Since 2.3.0.
 *   Meant for a matrix full below the diagonal with few diagonals above it (kl = m): n^2/2 elements, but a work memory of only
 *   about 2 n (ku + 1) numbers.  Any LU factorisation must store the n^2/2.
 *   row    is called once for each row: first for the full ones, then for the others, both in increasing order.
 *   data   is passed to row as it is.
 *   Since each row is seen only once, the solution is NOT checked in all the equations at the end.
 * ABSP_INCOMPATIBLE: as above.  ABSP_NOT_CONVERGED: NaN or infinity in a row, or overflow; x is set to NaN.
 * ABSP_STOPPED: row returned a value other than 0; nothing is written. */
ABSP_API int absp_dbanded_rows(absp_int m, absp_int n, absp_int kl, absp_int ku, absp_int border_rows, absp_int border_cols,
                               absp_drow row, void *data, const double *b,
                               double dep_tol, double res_tol, double *x, absp_int *rank);

/* Least squares and minimum norm for a sparse matrix, m x n, of any shape and rank, whose rows have their non-zeros CLOSE
 * TOGETHER (band matrices, splines, differences).  By orthogonal transformations, without iterations.  Since 2.3.0.
 *   With w the distance between the first and the last non-zero of a row: about (m + n) w^2 operations, n w numbers of memory
 *   (for minimum norm: the same with the columns).  The rows can be in any order for least squares, the columns for minimum norm.
 *   Any pattern is accepted, but if the non-zeros are far apart the cost is that of a dense matrix.
 *   dep_tol      < 0 means 1e-11.
 *   residual     (may be NULL) receives ||A x - b||;  rank may be NULL.
 *
 * absp_dsparse_lstsq:   min ||A x - b||.  Of all the solutions, x is the one of minimum norm.
 * absp_dsparse_minnorm: min ||x|| subject to A x = b.  res_tol as in absp_dsolve.
 *   ABSP_INCOMPATIBLE: no x satisfies all the equations; x is set to NaN.
 * Both: ABSP_NOT_CONVERGED: a number became too large; x is set to NaN. */
ABSP_API int absp_dsparse_lstsq(absp_int m, absp_int n,
                                const absp_int *row_ptr, const absp_int *col, const double *val,
                                const double *b, double dep_tol,
                                double *x, double *residual, absp_int *rank);
ABSP_API int absp_dsparse_minnorm(absp_int m, absp_int n,
                                  const absp_int *row_ptr, const absp_int *col, const double *val,
                                  const double *b, double dep_tol, double res_tol,
                                  double *x, double *residual, absp_int *rank);

/* The iterative methods.  Those called ABS are the same methods written as members of the ABS class: equal in
 * exact arithmetic, they lose less accuracy on ill-conditioned problems, because every new direction is
 * corrected against all the previous ones; for this they store 2 vectors per iteration (ABS_CRAIG 4).
 * "Products" are those with A or A' in one iteration.  The values never change. */
enum {
    ABSP_CG = 0,         /* A symmetric positive definite; 1 product */
    ABSP_GMRES = 1,      /* A square; 1 product, 1 vector stored per iteration */
    ABSP_LSQR = 2,       /* any shape, least squares; 2 products */
    ABSP_CRAIG = 3,      /* any shape, compatible system, minimum norm; 2 products */
    ABSP_ABS_CG = 4,     /* as ABSP_CG; 1 product */
    ABSP_ABS_GMRES = 5,  /* as ABSP_GMRES; 2 products */
    ABSP_ABS_LSQR = 6,   /* as ABSP_LSQR; 3 products */
    ABSP_ABS_CRAIG = 7,  /* as ABSP_CRAIG; 3 products, 4 in the iterations that need a second projection */
    ABSP_FRIDMAN = 8,    /* A symmetric, also indefinite; 1 product, no vectors stored (from version 2.3) */
    ABSP_BICG = 9        /* A square; 2 products, no vectors stored (from version 2.3) */
};

/* Solve A x = b, or minimise ||A x - b|| with the two LSQR, by an iterative method started from x = 0.
 *   The measure of the error is ||b - A x|| / ||b||, and ||A'(b - A x)|| / ||A'b|| for the two LSQR.
 *   tol       the iteration stops when the measure is <= tol.  tol <= 0 means 1e-8.  The two LSQR also stop
 *             when ||b - A x|| <= tol ||b||.
 *   max_iter  <= 0 means 2 n, and 2 max(m, n) for the two CRAIG.
 *   restart   GMRES and the ABS methods: number of iterations after which the stored vectors are forgotten,
 *             which limits the memory and may slow down or prevent the convergence; <= 0 means never.
 *             ABSP_LSQR and ABSP_BICG ignore it.  ABSP_CG, ABSP_CRAIG and ABSP_FRIDMAN store no vectors if it is 0;
 *             if it is k > 0 they correct each residual (FRIDMAN: each direction) against the latest k ones, if it is
 *             negative against all of them.
 *   residual  (may be NULL) receives the measure, computed again from x at the end.  It decides the status:
 *             rounding errors can make the method believe that it has converged when it has not.
 *   history   (may be NULL; otherwise max_iter > 0 is required, and there must be room for max_iter + 1
 *             numbers) receives the measure as seen by the method, at the start and after each iteration.
 *   iterations (may be NULL) = iterations performed.
 *   ABSP_FRIDMAN reduces the error at each step, and not the residual, which can grow for a while.  ABSP_BICG can meet a
 *   division by zero, or nearly, and stop: then try ABSP_GMRES or ABSP_LSQR.
 * ABSP_NOT_CONVERGED: x is the last point, or, with the ABS methods, FRIDMAN and BICG, the one with the smallest measure.
 * ABSP_NOT_POSITIVE_DEFINITE: ABSP_CG found a p with p'A p <= 0; x is the last point.
 * The symmetry of A is not checked. */
ABSP_API int absp_dsparse_krylov(int method, absp_int m, absp_int n,
                                 const absp_int *row_ptr, const absp_int *col, const double *val,
                                 const double *b, double tol, absp_int max_iter, absp_int restart,
                                 double *x, absp_int *iterations, double *residual, double *history);

/* Computes y = A x if transposed = 0, y = A'x if transposed = 1.  All the elements of y must be written. */
typedef int (*absp_dproduct)(int transposed, const double *x, double *y, void *data);

/* As absp_dsparse_krylov, for a matrix known only through its products.  The transposed product is never
 * asked for by ABSP_CG, ABSP_GMRES, ABSP_ABS_CG and ABSP_FRIDMAN.
 * ABSP_STOPPED: `product` returned a number different from 0; x is not meaningful. */
ABSP_API int absp_dkrylov(int method, absp_int m, absp_int n, absp_dproduct product, void *data,
                          const double *b, double tol, absp_int max_iter, absp_int restart,
                          double *x, absp_int *iterations, double *residual, double *history);

/* Quadratic programming with FEW equality constraints and many unknowns:
 *        minimise 1/2 p'G p - g'p   subject to   C p = c        (note the minus sign, as in absp_dkkt)
 *   G is n x n sparse symmetric (both triangles are given), positive definite on the null space of C; C is
 *   k x n sparse.  Conjugate gradients projected on the constraints by Huang's method, preconditioned by an incomplete
 *   Cholesky factorization of G when there is one (never if an element of the diagonal is not positive).  Besides G and C
 *   the memory is about k n numbers, plus nnz(G) + 10 n for the factor.
 *   tol <= 0 means 1e-10: the projection of G p - g, relative to those of g and of G p at the starting point.
 *   max_iter <= 0 means n.
 *   lambda (k elements), rank and iterations may be NULL:  G p + C' lambda = g.
 * ABSP_INCOMPATIBLE: the constraints contradict each other; p and lambda are set to NaN.
 * ABSP_NOT_POSITIVE_DEFINITE: G is not positive definite on the null space of C.
 * ABSP_NOT_CONVERGED: in these last two cases p is the last point, and satisfies the constraints. */
ABSP_API int absp_dsparse_kkt(absp_int n, absp_int k,
                              const absp_int *G_row_ptr, const absp_int *G_col, const double *G_val,
                              const double *g,
                              const absp_int *C_row_ptr, const absp_int *C_col, const double *C_val,
                              const double *c, double tol, double dep_tol, absp_int max_iter,
                              double *p, double *lambda, absp_int *rank, absp_int *iterations);

/* ---- nonlinear problems ------------------------------------------------------------------------ */

/* All of this section: since 2.2.0. */

/* Methods for F(x) = 0.  The values never change. */
enum {
    ABSP_NL_IMPLICIT_LU = 0,   /* nonlinear implicit LU (Brown's method) */
    ABSP_NL_HUANG = 1,         /* nonlinear Huang, by an orthonormal basis (Brent's method) */
    ABSP_NL_NEWTON = 2,        /* Newton, for comparison */
    ABSP_NL_QUASI_NEWTON = 3   /* quasi-Newton ABS (Huang): one Jacobian at the start, then corrections */
};

/* The equations, or their derivatives.
 *   i >= 0   (from 0) write into `out` the number f_i(x), or the n derivatives of f_i
 *   i = -1   write the n numbers F(x), or the n x n Jacobian by columns: out[i + j*n] = df_i / dx_j
 * Each function is called in only one of the two ways, see absp_dnonlinear.  x has n elements.  A point where
 * the function is not defined can be answered with NaN: the methods with safeguards then shorten the step. */
typedef int (*absp_dequations)(absp_int i, const double *x, double *out, void *data);

/* Solve F(x) = 0, n equations in n unknowns, starting from x0, by the nonlinear ABS methods: they treat one
 * equation at a time, each at the point that already satisfies the previous ones.
 *   whole      0: f and jacobian are called with i >= 0, one equation at a time.
 *              1: they are called with i = -1.  Simpler, but the whole F is computed even when one equation is
 *                 needed.  The latest values are remembered, so that no point is computed twice in a row.
 *                 ABSP_NL_QUASI_NEWTON then takes all the equations at the same point (Broyden's method).
 *   jacobian   may be NULL: derivatives by differences.  ABSP_NL_IMPLICIT_LU and ABSP_NL_HUANG need half of
 *              the differences of Newton's method when f is called one equation at a time.
 *   safeguards 1 (recommended): the equations are ordered by nonlinearity and the steps are shortened so
 *              that ||F|| decreases; ABSP_NL_QUASI_NEWTON computes the Jacobian again when that is not enough.
 *              0: the method as published, fast near a solution and unpredictable far from it.
 *   tol        solved when max |f_i(x)| <= tol.  tol <= 0 means 1e-10.  It is an ABSOLUTE value: write the
 *              equations in units that make it sensible.
 *   max_iter   <= 0 means 100.
 *   x          receives the best point found.  x and x0 may be the same array.
 *   fnorm      (may be NULL) receives max |f_i(x)|;  iterations and evaluations (calls of f) may be NULL.
 * ABSP_NOT_CONVERGED: no solution found from x0; absp_last_error() says why.  Try another x0.
 * ABSP_STOPPED: a callback asked to stop; x, fnorm, iterations and evaluations are not written. */
ABSP_API int absp_dnonlinear(int method, absp_int n, int whole,
                             absp_dequations f, absp_dequations jacobian, void *data,
                             const double *x0, int safeguards, double tol, absp_int max_iter,
                             double *x, double *fnorm, absp_int *iterations, absp_int *evaluations);

/* Methods for nonlinear least squares.  They differ in the point where the derivatives are taken.  The values
 * never change. */
enum {
    ABSP_NLS_PREDICTED = 0,   /* ABS: column j of the Jacobian at the point reached after j steps */
    ABSP_NLS_REFRESHED = 1,   /* ABS, with one more derivative and value of f per step: more robust local
                                 convergence when the residuals are large */
    ABSP_NLS_GAUSS_NEWTON = 2,/* the whole Jacobian at one point (Levenberg-Marquardt): the most reliable
                                 when x0 is far from the solution */
    ABSP_NLS_COLUMNS = 3      /* as PREDICTED, but f too is computed at each of those points: with the damping, the
                                 algorithm of Spedicato and Huang (1992) */
};

/* d = NULL: write the m numbers f(x) into out.  Otherwise: write the m numbers J(x) d, J the Jacobian. */
typedef int (*absp_dresiduals)(const double *x, const double *d, double *out, void *data);

/* Minimise ||f(x)||^2, m functions of n unknowns, starting from x0, by the orthogonally scaled ABS methods with
 * Levenberg-Marquardt damping.
 *   derivatives  1: the callback is called with d too.  0: never, derivatives by differences.
 *   tol          stationary when the cosine of the angle between f and each direction tried is <= tol.
 *                tol <= 0 means 1e-10.  The iteration also ends well when f'f cannot decrease any more in
 *                double precision.
 *   max_iter     <= 0 means 200.
 *   x            receives the best point found.  x and x0 may be the same array.
 *   sum_squares  (may be NULL) receives f(x)'f(x);  iterations and evaluations (calls of the callback with
 *                d = NULL) may be NULL.
 * The point found is stationary, usually a LOCAL minimum.
 * ABSP_NOT_CONVERGED, ABSP_STOPPED: as in absp_dnonlinear. */
ABSP_API int absp_dnonlinear_lstsq(int method, absp_int m, absp_int n,
                                   absp_dresiduals f, int derivatives, void *data,
                                   const double *x0, double tol, absp_int max_iter,
                                   double *x, double *sum_squares, absp_int *iterations, absp_int *evaluations);

/* f(x), and its gradient (n numbers) unless gradient is NULL.  Where f is not defined it can be answered with NaN: the step
 * is then shortened. */
typedef int (*absp_dobjective)(const double *x, double *f, double *gradient, void *data);

/* Minimise a smooth function of n unknowns under linear constraints, starting from x0:
 *        minimise f(x)   subject to   A x = b ,  C x <= d
 * by an active-set method whose directions are given by Xia's form of the Abaffian, with quasi-Newton (BFGS)
 * updates: about n^2 operations per iteration, besides the calls of f.
 *   derivatives  1: the callback computes the gradient.  0: it is called with gradient = NULL only, 2 n + 1 times per point;
 *                the differences leave the constraints by up to 1e-5 of the largest |x_j|.  Otherwise all the points at which f is
 *                called satisfy the constraints, apart from rounding errors.
 *   A, b, C, d   as in absp_dqp; m and k may be 0.  Redundant rows are accepted.
 *   x0           needs not satisfy the constraints: the nearest point that does is used instead.
 *   tol          (<= 0 means 1e-7) stationary when max |grad f + A'y + C'z| <= tol max |grad f|, or when the decrease of f still
 *                expected is below tol^2 |f|.  So the answer does not depend on the units of f and x.
 *   max_iter     <= 0 means 200 + 20 (n + k).
 *   x            receives the last point, which satisfies the constraints.  x and x0 may be the same array.
 *   y, z         (m and k elements, may be NULL) receive the multipliers: grad f + A'y + C'z = 0, z >= 0, z_i = 0 where
 *                C x < d.
 *   value        f(x);  value, iterations and evaluations (calls of f) may be NULL.
 * The point found is stationary, usually a LOCAL minimum.
 * ABSP_INCOMPATIBLE: no point satisfies the constraints (absp_dfeasible gives a proof); x, y, z, value are NaN.
 * ABSP_UNBOUNDED: f decreases without limit starting from x.
 * ABSP_NOT_CONVERGED: absp_last_error() says why.  ABSP_STOPPED: the callback asked to stop; nothing is written. */
ABSP_API int absp_dminimize(absp_int n, absp_int m, absp_int k,
                            absp_dobjective f, int derivatives, void *data,
                            const double *A, absp_int lda, const double *b,
                            const double *C, absp_int ldc, const double *d,
                            const double *x0, double tol, absp_int max_iter,
                            double *x, double *y, double *z, double *value,
                            absp_int *iterations, absp_int *evaluations);

/* Methods for absp_dsparse_secant and absp_dsparse_minimize.  The values never change. */
enum {
    ABSP_SECANT_EXPLICIT = 0,     /* symmetric; one row after the other, by an explicit formula (Spedicato, Zhao 1993) */
    ABSP_SECANT_LEAST_CHANGE = 1, /* symmetric; the nearest to the old matrix (Marwil, Toint): twice the work per update */
    ABSP_SECANT_GENERAL = 2,      /* not symmetric, any shape: each row by the same formula (Schubert) */
    ABSP_SECANT_DEFINITE = 3,     /* symmetric positive definite: EXPLICIT, then a correction if needed */
    ABSP_HESSIAN_DIFFERENCES = 4  /* absp_dsparse_minimize only: differences of gradients, at each iteration */
};

/* Quasi-Newton update of a sparse matrix: find new_B with the same pattern as B and
 *        new_B d = y .
 * B is m x n, given by rows.  Here the pattern matters: zeros can be stored, and are elements that may change; the elements not
 * stored stay zero.  The columns must not be repeated inside a row.  For the symmetric methods m = n, and
 * both triangles are given, equal; new_B is then symmetric.
 *   fixed   (one number per stored element, may be NULL): not 0 = the value in B is prescribed and must not change.  The
 *           symmetric methods need it equal for (i,j) and (j,i).
 *   new_val receives the values of new_B, in the order of val.  new_val and val may be the same array.
 *   failed  (may be NULL) receives -1, or the first row that cannot satisfy the equation.
 * With the diagonal stored and not prescribed, the symmetric methods satisfy the equation whenever it is possible.
 * ABSP_INCOMPATIBLE: at least one row has d_j = 0 in all its free elements, and its prescribed elements do not give y_i.  The
 *   other rows satisfy the equation.
 * ABSP_NOT_POSITIVE_DEFINITE: only ABSP_SECANT_DEFINITE; no definite matrix was found.  There is none if d'y <= 0.
 *   new_val then receives the result of ABSP_SECANT_EXPLICIT. */
ABSP_API int absp_dsparse_secant(int method, absp_int m, absp_int n,
                                 const absp_int *row_ptr, const absp_int *col, const double *val, const int *fixed,
                                 const double *d, const double *y,
                                 double *new_val, absp_int *failed);

/* Minimise a smooth function of MANY unknowns, without constraints, when most elements of its Hessian are known to be
 * zero, starting from x0.  A trust-region method: each step costs a few products with a sparse matrix.
 *   row_ptr, col  the elements of the Hessian that can be different from zero (n x n, both triangles; the diagonal is
 *                 added if missing).
 *   method        how the Hessian is approximated: not GENERAL nor DEFINITE.  EXPLICIT is recommended: one gradient per
 *                 iteration.  DIFFERENCES needs fewer iterations and, at each of them, as many gradients more as the
 *                 pattern requires (3 for a tridiagonal one).
 *   f             is always called with a gradient.
 *   tol           (<= 0 means 1e-7) converged when max |g_i| <= tol max(1, max |g_i(x0)|).
 *   max_iter      <= 0 means 1000.
 *   x             receives the last point, the best one.  x and x0 may be the same array.
 *   value, gradient (n elements), iterations and evaluations (calls of f) may be NULL.
 * The point found is stationary, usually a LOCAL minimum.
 * ABSP_NOT_CONVERGED: absp_last_error() says why; also when f has no minimum.  ABSP_STOPPED: nothing is written. */
ABSP_API int absp_dsparse_minimize(int method, absp_int n, const absp_int *row_ptr, const absp_int *col,
                                   absp_dobjective f, void *data,
                                   const double *x0, double tol, absp_int max_iter,
                                   double *x, double *value, double *gradient,
                                   absp_int *iterations, absp_int *evaluations);

/* ---- integer systems, exact ----------------------------------------------------------------- */

/* All of this section: since 2.1.0; absp_iinequalities and absp_ilp since 2.2.0.
 * The data are 64-bit integers.  The results may be much larger, whatever the size of the data (in a
 * Hermite form they are often as large as a determinant), so they are returned in an opaque object, a
 * matrix of integers of ANY size.  Read it with absp_integers_get when the entries fit in 64 bits, and
 * with absp_integers_text otherwise.  Release it with absp_integers_free. */
typedef struct absp_integers absp_integers;   /* opaque */

/* How the intermediate numbers are kept small.  The solutions are equivalent, not identical.  The values
 * never change. */
enum {
    ABSP_REDUCE_EACH_STEP = 0,  /* recommended: reduce the null-space basis (LLL) after each equation */
    ABSP_REDUCE_AT_END = 1,     /* reduce it once: short results, large intermediate numbers */
    ABSP_REDUCE_NEVER = 2       /* the ABS method alone: faster on small problems, long results */
};

/* All the INTEGER solutions of A x = b, by the integer ABS method (Esmaeili, Mahdavi-Amiri, Spedicato
 * 2001).  A is m x n, of any shape and rank.
 *   x receives an n x 1 object, N an n x (n - rank) one: the integer solutions are exactly x + N q with
 *   q an integer vector, and the columns of N are a basis of the integer null space.  x and N may be NULL
 *   if not wanted.  rank and equation may be NULL.
 *   equation receives -1, or the row (from 0) at which the method found that there is no solution.
 * ABSP_INCOMPATIBLE: row `equation` contradicts the previous ones, there is no real solution either.
 * ABSP_NO_INTEGER_SOLUTION: the rows up to `equation` have real solutions, but no integer one.
 *   In both cases *x and *N are set to NULL, and rank counts only the rows examined. */
ABSP_API int absp_isolve(absp_int m, absp_int n, const int64_t *A, absp_int lda, const int64_t *b,
                         int reduction,
                         absp_integers **x, absp_integers **N, absp_int *rank, absp_int *equation);

/* Hermite normal form:  A U = [L 0],  with U an n x n integer matrix of determinant +1 or -1.
 *   L receives an m x rank object, U an n x n one; either may be NULL.  Column j of L starts at row
 *   pivot_rows[j]; its first entry is positive and larger than the entries on its left, which are not
 *   negative.  With full row rank L is lower triangular.  L is unique, U is not.
 *   pivot_rows (may be NULL) has room for m elements; the first `rank` are written. */
ABSP_API int absp_ihermite(absp_int m, absp_int n, const int64_t *A, absp_int lda, int reduction,
                           absp_integers **L, absp_integers **U, absp_int *rank, absp_int *pivot_rows);

/* All the INTEGER solutions of the inequalities A x <= b, with A m x n of full row rank, so m <= n (Esmaeili,
 * Mahdavi-Amiri, Spedicato 2001).  They always exist.  Each one is written in exactly one way as
 *        X_k - M eta + N q ,      eta >= 0 and q integer vectors, X_k one of the columns of X.
 *   X  receives an n x K object.  K can be very large: if it is above max_points only one solution is computed, and
 *      complete (may be NULL) receives 0 instead of 1.  max_points must be >= 1.
 *   M  receives an n x m object: A M is diagonal and positive.  N an n x (n - m) one, a basis of the integer null space.
 *   X, M and N may be NULL if not wanted.
 * ABSP_DEPENDENT_ROWS: this method does not apply; X, M and N are set to NULL. */
ABSP_API int absp_iinequalities(absp_int m, absp_int n, const int64_t *A, absp_int lda, const int64_t *b,
                                int reduction, absp_int max_points,
                                absp_integers **X, absp_integers **M, absp_integers **N, int *complete);

/* Integer linear programming with at most as many inequalities as unknowns, exact:
 *        minimise c'x   subject to   A x <= b ,  x integer        (A m x n of full row rank)
 * The unknowns have no sign: x >= 0 must be written among the inequalities.
 *   max_steps  limits the work, measured in elementary steps.  <= 0: a default that always finds the optimum when the vectors
 *              A x are at least one integer vector out of 2 millions (for m = n: |det A| up to 2 millions), and beyond that
 *              only on favourable problems.
 *   x          receives an n x 1 object that satisfies the inequalities, whatever the status is.
 *   value      a 1 x 1 object, c'x.
 *   ray        an n x 1 object if the status is ABSP_UNBOUNDED, NULL otherwise: x + k ray satisfies the inequalities for every
 *              integer k >= 0, and c'ray < 0.
 *   bound      a 1 x 1 object: no solution has c'x below it.  It is the optimum of the real problem, rounded up; NULL if unbounded.
 *   x, value, ray and bound may be NULL if not wanted.
 * ABSP_UNBOUNDED.  ABSP_NOT_CONVERGED: max_steps reached; x is the best point found.
 * ABSP_DEPENDENT_ROWS: this method does not apply; all the objects are set to NULL. */
ABSP_API int absp_ilp(absp_int m, absp_int n, const int64_t *c, const int64_t *A, absp_int lda, const int64_t *b,
                      absp_int max_steps,
                      absp_integers **x, absp_integers **value, absp_integers **ray, absp_integers **bound);

/* Number of rows and columns; either pointer may be NULL. */
ABSP_API int absp_integers_size(const absp_integers *M, absp_int *rows, absp_int *columns);

/* Copy all the entries into V, column-major with ldv >= max(1, rows).
 * ABSP_TOO_LARGE: at least one does not fit in 64 bits.  V is not touched. */
ABSP_API int absp_integers_get(const absp_integers *M, int64_t *V, absp_int ldv);

/* Entry (i,j), counted from 0, in decimal digits with a possible "-" and a final zero byte.
 *   length (may be NULL) receives the number of characters without the final zero.  Call first with
 *   text = NULL to know it, then with size >= length + 1. */
ABSP_API int absp_integers_text(const absp_integers *M, absp_int i, absp_int j,
                                char *text, absp_int size, absp_int *length);

/* Release the object.  NULL is accepted. */
ABSP_API void absp_integers_free(absp_integers *M);

#ifdef __cplusplus
}
#endif
#endif /* ABSPACK_H */
