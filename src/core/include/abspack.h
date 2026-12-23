/* abspack.h - the stable C interface of ABSPACK 2.
 *
 * This is the ONLY header that bindings (Python, R, Julia, Fortran, ...) need.  It is plain C99, it
 * exposes no C++ type and no struct, only numbers, arrays and one opaque handle, so that it can be
 * called from any language.  Full description with examples: docs/C_API.md.
 *
 * CONVENTIONS, the same for every function
 *   Names       absp_d<operation>.  The "d" means double precision, as in LAPACK.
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
 *                          absp_dstochastic, absp_dqp, absp_dfeasible).  Smaller values
 *                          suit matrices known to have full rank with a condition number above 1e12;
 *                          on the others rounding errors may then be taken for new equations.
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
 *   Threads     all functions can be called from several threads at the same time; one stream handle
 *               must be used by one thread at a time.
 */
#ifndef ABSPACK_H
#define ABSPACK_H

#include <stdint.h>

#define ABSP_VERSION_MAJOR 2
#define ABSP_VERSION_MINOR 1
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
    ABSP_NOT_POSITIVE_DEFINITE = 4,  /* the matrix G is not positive definite (absp_dqp) */
    ABSP_NO_INTEGER_SOLUTION = 5,    /* there are real solutions, but no integer one (absp_isolve) */
    ABSP_TOO_LARGE = 6,              /* a result does not fit in 64 bits (absp_integers_get) */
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
 *            an estimate of the error of the solution without refinement.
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
 * ABSP_NOT_CONVERGED: x and y are the best point found.  Infeasible and unbounded problems end here
 *   too: they are not told apart. */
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
 *   tol <= 0 means 1e-10: violation accepted, for rows scaled to norm 1, relative to 1 + |right-hand
 *   side| + max|x_j|.  dep_tol is the usual test, with default 1e-10 in this function.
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
 * ABSP_NOT_POSITIVE_DEFINITE: x1_cov is not positive semidefinite (only partly detected).  In both
 *   cases x, x_cov and G are set to NaN. */
ABSP_API int absp_dstochastic(int kind, absp_int m, absp_int n, const double *A, absp_int lda,
                              const double *b_mean, const double *b_cov, absp_int ldb_cov,
                              const double *x1_mean, const double *x1_cov, absp_int ldx1_cov,
                              double dep_tol, double res_tol, double sd_tol,
                              double *x, double *x_cov, absp_int ldx_cov, double *G, absp_int ldg,
                              absp_int *rank);

/* ---- equations arriving one at a time ------------------------------------------------------- */

typedef struct absp_dstream absp_dstream;   /* opaque */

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

/* ---- integer systems, exact ----------------------------------------------------------------- */

/* All of this section: since 2.1.0.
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
