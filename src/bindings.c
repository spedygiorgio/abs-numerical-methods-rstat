/* bindings.c - calls the C interface of ABSPACK (core/include/abspack.h) from R.
 *
 * Division of the work: the R functions check the arguments, convert them to matrices and vectors of
 * doubles of the right size, and turn the status into an R error; here there are only the calls.
 *
 * Every function that solves a problem returns a list whose first two elements are
 *     status    the integer returned by the library (0 = success)
 *     message   the explanation of a status different from 0, otherwise ""
 * followed by the results.  No R error leaves these functions while the library is at work, so nothing is left
 * allocated; for the errors of the functions written by the user see "functions written in R" below.
 *
 * Complex numbers are pairs (real part, imaginary part) for both R and ABSPACK.
 *
 * R stores matrices by columns, as ABSPACK does: no copy is needed.  The indices of sparse matrices are copied,
 * because those of R have 32 bits and those of ABSPACK 64.
 */
#include <inttypes.h>
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include "abspack.h"

/* ---- arguments and results -------------------------------------------------------------------- */

/* Leading dimension of a matrix stored without gaps: at least 1, even for no rows. */
static absp_int leading(absp_int rows) { return rows > 1 ? rows : 1; }

/* Address of an optional argument: the C interface wants NULL where R has NULL. */
static const double *optional(SEXP x) { return isNull(x) ? NULL : REAL(x); }

/* Arrays for the results.  They start from NaN: something never written cannot pass for a number. */
static SEXP nan_vector(R_xlen_t n) {
    SEXP x = allocVector(REALSXP, n);
    for (R_xlen_t i = 0; i < n; ++i) REAL(x)[i] = R_NaN;
    return x;
}

static SEXP nan_complex_matrix(int rows, int columns) {
    SEXP x = PROTECT(allocMatrix(CPLXSXP, rows, columns));
    for (R_xlen_t i = 0; i < XLENGTH(x); ++i) COMPLEX(x)[i].r = COMPLEX(x)[i].i = R_NaN;
    UNPROTECT(1);
    return x;
}

static SEXP nan_matrix(int rows, int columns) {
    SEXP x = PROTECT(allocMatrix(REALSXP, rows, columns));
    for (R_xlen_t i = 0; i < XLENGTH(x); ++i) REAL(x)[i] = R_NaN;
    UNPROTECT(1);
    return x;
}

/* The list  status, message, <results>.  `names` ends with NULL; the results must be protected by the
 * caller.  To be called right after the function of the library, whose message is read here. */
static SEXP answer(int status, const char **names, SEXP *results) {
    /* A copy, because the message lasts only until the next call to the library. */
    char message[1024] = "";
    if (status != ABSP_OK) snprintf(message, sizeof message, "%s", absp_last_error());
    int count = 0;
    while (names[count]) ++count;
    SEXP list = PROTECT(allocVector(VECSXP, count + 2));
    SEXP labels = PROTECT(allocVector(STRSXP, count + 2));
    SET_VECTOR_ELT(list, 0, ScalarInteger(status));
    SET_STRING_ELT(labels, 0, mkChar("status"));
    SET_VECTOR_ELT(list, 1, mkString(message));
    SET_STRING_ELT(labels, 1, mkChar("message"));
    for (int i = 0; i < count; ++i) {
        SET_VECTOR_ELT(list, i + 2, results[i]);
        SET_STRING_ELT(labels, i + 2, mkChar(names[i]));
    }
    setAttrib(list, R_NamesSymbol, labels);
    UNPROTECT(2);
    return list;
}

/* A number of equations, unknowns or steps.  All of them fit in an R integer, because the matrices do. */
static SEXP count(absp_int value) { return ScalarInteger((int)value); }

/* ---- information ------------------------------------------------------------------------------ */

static SEXP bind_info(void) {
    SEXP list = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(list, 0, ScalarInteger(absp_version()));
    SET_VECTOR_ELT(list, 1, mkString(absp_blas()));
    UNPROTECT(1);
    return list;
}

/* ---- linear systems and least squares ---------------------------------------------------------- */

/* A is m x n, B is m x nrhs.  method: 0 absp_dsolve, 1 absp_dminnorm, 2 absp_dlstsq, 3 absp_dlstsq_refined. */
static SEXP bind_system(SEXP method, SEXP A, SEXP B, SEXP dep_tol, SEXP res_tol) {
    const int m = nrows(A), n = ncols(A), nrhs = ncols(B);
    const double dt = asReal(dep_tol), rt = asReal(res_tol);
    SEXP X = PROTECT(nan_matrix(n, nrhs));
    SEXP change = PROTECT(nan_vector(nrhs));
    absp_int rank = 0;
    int status = ABSP_INTERNAL;
    switch (asInteger(method)) {
    case 0:
        status = absp_dsolve(m, n, nrhs, REAL(A), leading(m), REAL(B), leading(m), dt, rt, REAL(X), leading(n), &rank);
        break;
    case 1:
        status = absp_dminnorm(m, n, nrhs, REAL(A), leading(m), REAL(B), leading(m), dt, rt, REAL(X), leading(n), &rank);
        break;
    case 2:
        status = absp_dlstsq(m, n, nrhs, REAL(A), leading(m), REAL(B), leading(m), dt, REAL(X), leading(n), &rank);
        break;
    case 3:
        status = absp_dlstsq_refined(m, n, nrhs, REAL(A), leading(m), REAL(B), leading(m), dt, REAL(X), leading(n),
                                     &rank, REAL(change));
        break;
    }
    const char *names[] = {"x", "rank", "change", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {X, rank_r, change};
    SEXP list = answer(status, names, results);
    UNPROTECT(3);
    return list;
}

/* The same for complex A and B.  method: 0 absp_zsolve, 1 absp_zminnorm, 2 absp_zlstsq. */
static SEXP bind_complex_system(SEXP method, SEXP A, SEXP B, SEXP dep_tol, SEXP res_tol) {
    const int m = nrows(A), n = ncols(A), nrhs = ncols(B);
    const double dt = asReal(dep_tol), rt = asReal(res_tol);
    const double *a = (const double *)COMPLEX(A), *b = (const double *)COMPLEX(B);
    SEXP X = PROTECT(nan_complex_matrix(n, nrhs));
    double *x = (double *)COMPLEX(X);
    absp_int rank = 0;
    int status = ABSP_INTERNAL;
    switch (asInteger(method)) {
    case 0: status = absp_zsolve(m, n, nrhs, a, leading(m), b, leading(m), dt, rt, x, leading(n), &rank); break;
    case 1: status = absp_zminnorm(m, n, nrhs, a, leading(m), b, leading(m), dt, rt, x, leading(n), &rank); break;
    case 2: status = absp_zlstsq(m, n, nrhs, a, leading(m), b, leading(m), dt, x, leading(n), &rank); break;
    }
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {X, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

/* A is real or complex.  Rank of A and, if `basis` is true, an n x n matrix whose first n - rank columns are the basis. */
static SEXP bind_nullspace(SEXP A, SEXP dep_tol, SEXP basis) {
    const int m = nrows(A), n = ncols(A);
    const int complex = isComplex(A);
    SEXP Z = PROTECT(!asLogical(basis) ? R_NilValue : complex ? nan_complex_matrix(n, n) : nan_matrix(n, n));
    absp_int rank = 0;
    const int status =
        complex ? absp_znullspace(m, n, (const double *)COMPLEX(A), leading(m), asReal(dep_tol),
                                  isNull(Z) ? NULL : (double *)COMPLEX(Z), leading(n), &rank)
                : absp_dnullspace(m, n, REAL(A), leading(m), asReal(dep_tol), isNull(Z) ? NULL : REAL(Z), leading(n), &rank);
    const char *names[] = {"Z", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {Z, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

/* ---- optimisation ------------------------------------------------------------------------------ */

static SEXP bind_kkt(SEXP G, SEXP g, SEXP C, SEXP c, SEXP dep_tol, SEXP res_tol) {
    const int n = nrows(G), k = nrows(C);
    SEXP x = PROTECT(nan_vector(n)), multipliers = PROTECT(nan_vector(k));
    absp_int rank = 0;
    const int status = absp_dkkt(n, k, REAL(G), leading(n), REAL(g), REAL(C), leading(k), REAL(c),
                                 asReal(dep_tol), asReal(res_tol), REAL(x), REAL(multipliers), &rank);
    const char *names[] = {"x", "multipliers", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, multipliers, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(3);
    return list;
}

static SEXP bind_qp(SEXP G, SEXP g, SEXP A, SEXP b, SEXP C, SEXP d, SEXP tol, SEXP dep_tol, SEXP max_iter) {
    const int n = nrows(G), m = nrows(A), k = nrows(C);
    SEXP x = PROTECT(nan_vector(n)), y = PROTECT(nan_vector(m)), z = PROTECT(nan_vector(k));
    absp_int iterations = 0;
    const int status = absp_dqp(n, m, k, REAL(G), leading(n), REAL(g), REAL(A), leading(m), REAL(b),
                                REAL(C), leading(k), REAL(d), asReal(tol), asReal(dep_tol), asInteger(max_iter),
                                REAL(x), REAL(y), REAL(z), &iterations);
    const char *names[] = {"x", "y", "z", "iterations", NULL};
    SEXP iterations_r = PROTECT(count(iterations));
    SEXP results[] = {x, y, z, iterations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

/* Called by R when the sequence is no longer reachable. */
static void release_qp_sequence(SEXP pointer) {
    absp_dqp_free((absp_dqp_sequence *)R_ExternalPtrAddr(pointer));
    R_ClearExternalPtr(pointer);
}

static SEXP bind_qp_create(SEXP G, SEXP A, SEXP C, SEXP tol, SEXP dep_tol, SEXP max_iter) {
    const int n = nrows(G), m = nrows(A), k = nrows(C);
    /* The R object comes first: if R runs out of memory there is nothing to release yet. */
    SEXP pointer = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(pointer, release_qp_sequence, TRUE);
    absp_dqp_sequence *sequence = NULL;
    const int status = absp_dqp_create(n, m, k, REAL(G), leading(n), REAL(A), leading(m), REAL(C), leading(k),
                                       asReal(tol), asReal(dep_tol), asInteger(max_iter), &sequence);
    if (status == ABSP_OK) R_SetExternalPtrAddr(pointer, sequence);
    const char *names[] = {"pointer", NULL};
    SEXP results[] = {pointer};
    SEXP list = answer(status, names, results);
    UNPROTECT(1);
    return list;
}

static SEXP bind_qp_next(SEXP pointer, SEXP g, SEXP b, SEXP d) {
    absp_dqp_sequence *sequence = (absp_dqp_sequence *)R_ExternalPtrAddr(pointer);
    /* The address is lost when a session is saved and loaded again. */
    if (!sequence) error("this sequence was saved or copied from another R session, and cannot be used: create it again");
    SEXP x = PROTECT(nan_vector(length(g))), y = PROTECT(nan_vector(length(b))), z = PROTECT(nan_vector(length(d)));
    absp_int iterations = 0;
    const int status = absp_dqp_next(sequence, REAL(g), REAL(b), REAL(d), REAL(x), REAL(y), REAL(z), &iterations);
    const char *names[] = {"x", "y", "z", "iterations", NULL};
    SEXP iterations_r = PROTECT(count(iterations));
    SEXP results[] = {x, y, z, iterations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

static SEXP bind_feasible(SEXP A, SEXP b, SEXP C, SEXP d, SEXP tol, SEXP dep_tol, SEXP max_iter) {
    const int n = ncols(A), m = nrows(A), k = nrows(C);
    SEXP x = PROTECT(nan_vector(n)), y = PROTECT(nan_vector(m)), z = PROTECT(nan_vector(k));
    const int status = absp_dfeasible(n, m, k, REAL(A), leading(m), REAL(b), REAL(C), leading(k), REAL(d),
                                      asReal(tol), asReal(dep_tol), asInteger(max_iter),
                                      REAL(x), REAL(y), REAL(z), NULL);
    const char *names[] = {"x", "y", "z", NULL};
    SEXP results[] = {x, y, z};
    SEXP list = answer(status, names, results);
    UNPROTECT(3);
    return list;
}

/* upper is NULL or has n elements, possibly infinite. */
static SEXP bind_lp(SEXP A, SEXP b, SEXP c, SEXP upper, SEXP tol, SEXP max_iter) {
    const int m = nrows(A), n = ncols(A);
    SEXP x = PROTECT(nan_vector(n)), y = PROTECT(nan_vector(m));
    double objective = R_NaN;
    absp_int iterations = 0;
    const int status = absp_dlp(m, n, REAL(A), leading(m), REAL(b), REAL(c), optional(upper),
                                asReal(tol), asInteger(max_iter), REAL(x), REAL(y), &objective, &iterations);
    const char *names[] = {"x", "y", "objective", "iterations", NULL};
    SEXP objective_r = PROTECT(ScalarReal(objective)), iterations_r = PROTECT(count(iterations));
    SEXP results[] = {x, y, objective_r, iterations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

/* ---- random right-hand side --------------------------------------------------------------------- */

/* b_cov, x_mean and x_cov may be NULL. */
static SEXP bind_stochastic(SEXP conditional, SEXP A, SEXP b, SEXP b_cov, SEXP x_mean, SEXP x_cov,
                            SEXP dep_tol, SEXP res_tol, SEXP sd_tol) {
    const int m = nrows(A), n = ncols(A);
    SEXP x = PROTECT(nan_vector(n)), cov = PROTECT(nan_matrix(n, n)), G = PROTECT(nan_matrix(n, m));
    absp_int rank = 0;
    const int status = absp_dstochastic(asLogical(conditional) ? ABSP_STOCH_CONDITIONAL : ABSP_STOCH_MIN_VARIANCE,
                                        m, n, REAL(A), leading(m), REAL(b), optional(b_cov), leading(m),
                                        optional(x_mean), optional(x_cov), leading(n),
                                        asReal(dep_tol), asReal(res_tol), asReal(sd_tol),
                                        REAL(x), REAL(cov), leading(n), REAL(G), leading(n), &rank);
    const char *names[] = {"x", "cov", "G", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, cov, G, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

/* ---- sparse matrices ---------------------------------------------------------------------------- */

/* A sparse matrix by rows.  In R it is a list made by as_rows() in R/arguments.R:
 *     m, n, row_ptr (m + 1 integers), col (counted from 0), val. */
typedef struct {
    absp_int m, n;
    const absp_int *row_ptr, *col;
    const double *val;
} sparse_rows;

/* 64-bit copy of a vector of integers.  R releases the memory at the end of .Call. */
static const absp_int *as_absp_int(SEXP x) {
    const R_xlen_t size = XLENGTH(x);
    absp_int *copy = (absp_int *)R_alloc(size > 0 ? (size_t)size : 1, sizeof(absp_int));
    for (R_xlen_t i = 0; i < size; ++i) copy[i] = INTEGER(x)[i];
    return copy;
}

static sparse_rows as_sparse_rows(SEXP list) {
    sparse_rows A;
    A.m = asInteger(VECTOR_ELT(list, 0));
    A.n = asInteger(VECTOR_ELT(list, 1));
    A.row_ptr = as_absp_int(VECTOR_ELT(list, 2));
    A.col = as_absp_int(VECTOR_ELT(list, 3));
    A.val = REAL(VECTOR_ELT(list, 4));
    return A;
}

static SEXP bind_sparse_solve(SEXP A_r, SEXP b, SEXP pivoting, SEXP dep_tol, SEXP res_tol) {
    const sparse_rows A = as_sparse_rows(A_r);
    SEXP x = PROTECT(nan_vector((R_xlen_t)A.n));
    absp_int rank = 0;
    const int status = absp_dsparse_solve(A.m, A.n, A.row_ptr, A.col, A.val, REAL(b), asInteger(pivoting),
                                          asReal(dep_tol), asReal(res_tol), REAL(x), &rank, NULL);
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

static SEXP bind_sparse_lstsq(SEXP A_r, SEXP b, SEXP dep_tol) {
    const sparse_rows A = as_sparse_rows(A_r);
    SEXP x = PROTECT(nan_vector((R_xlen_t)A.n));
    double residual = R_NaN;
    absp_int rank = 0;
    const int status = absp_dsparse_lstsq(A.m, A.n, A.row_ptr, A.col, A.val, REAL(b), asReal(dep_tol), REAL(x), &residual, &rank);
    const char *names[] = {"x", "rank", "residual", NULL};
    SEXP rank_r = PROTECT(count(rank)), residual_r = PROTECT(ScalarReal(residual));
    SEXP results[] = {x, rank_r, residual_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(3);
    return list;
}

static SEXP bind_sparse_minnorm(SEXP A_r, SEXP b, SEXP dep_tol, SEXP res_tol) {
    const sparse_rows A = as_sparse_rows(A_r);
    SEXP x = PROTECT(nan_vector((R_xlen_t)A.n));
    absp_int rank = 0;
    const int status = absp_dsparse_minnorm(A.m, A.n, A.row_ptr, A.col, A.val, REAL(b), asReal(dep_tol), asReal(res_tol), REAL(x),
                                            NULL, &rank);
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

/* The last p columns and the last q rows are matrices, with no columns or no rows if there is no border. */
static SEXP bind_banded_solve(SEXP kl, SEXP ku, SEXP ab, SEXP last_cols, SEXP last_rows, SEXP b, SEXP dep_tol, SEXP res_tol) {
    const absp_int m = XLENGTH(b), q = nrows(last_rows), p = ncols(last_cols), n = (absp_int)ncols(ab) + p;
    SEXP x = PROTECT(nan_vector((R_xlen_t)n));
    absp_int rank = 0;
    const int status = absp_dbanded_solve(m, n, asInteger(kl), asInteger(ku), q, p, REAL(ab), nrows(ab), REAL(last_cols),
                                          leading(m - q), REAL(last_rows), leading(q), REAL(b), asReal(dep_tol), asReal(res_tol),
                                          REAL(x), &rank);
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

static SEXP bind_sparse_kkt(SEXP G_r, SEXP g, SEXP C_r, SEXP c, SEXP tol, SEXP dep_tol, SEXP max_iter) {
    const sparse_rows G = as_sparse_rows(G_r), C = as_sparse_rows(C_r);
    SEXP x = PROTECT(nan_vector((R_xlen_t)G.n)), multipliers = PROTECT(nan_vector((R_xlen_t)C.m));
    absp_int rank = 0, iterations = 0;
    const int status = absp_dsparse_kkt(G.n, C.m, G.row_ptr, G.col, G.val, REAL(g), C.row_ptr, C.col, C.val, REAL(c),
                                        asReal(tol), asReal(dep_tol), asInteger(max_iter), REAL(x), REAL(multipliers),
                                        &rank, &iterations);
    const char *names[] = {"x", "multipliers", "rank", "iterations", NULL};
    SEXP rank_r = PROTECT(count(rank)), iterations_r = PROTECT(count(iterations));
    SEXP results[] = {x, multipliers, rank_r, iterations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

/* fixed is NULL or has one integer for each stored number.  failed counts from 0, and is -1 if there is no such row. */
static SEXP bind_sparse_secant(SEXP method, SEXP B_r, SEXP fixed, SEXP d, SEXP y) {
    const sparse_rows B = as_sparse_rows(B_r);
    SEXP val = PROTECT(nan_vector(XLENGTH(VECTOR_ELT(B_r, 4))));
    absp_int failed = -1;
    const int status = absp_dsparse_secant(asInteger(method), B.m, B.n, B.row_ptr, B.col, B.val,
                                           isNull(fixed) ? NULL : INTEGER(fixed), REAL(d), REAL(y), REAL(val), &failed);
    const char *names[] = {"val", "failed", NULL};
    SEXP failed_r = PROTECT(count(failed));
    SEXP results[] = {val, failed_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

/* ---- functions written in R ---------------------------------------------------------------------- */

/* The library calls a function of the user, and that function may fail or be interrupted.  R would then jump
 * straight to its own error handler, over the C++ code of the library, whose memory would be lost.  So the jump is
 * stopped half-way, in this order:
 *   1. R_UnwindProtect() runs the R function; if R wants to jump, it first calls stop_jump();
 *   2. stop_jump() goes back to call_r(), which is still on this side of the library;
 *   3. call_r() returns 1, the library releases its memory and returns ABSP_STOPPED;
 *   4. finish_jump() lets R continue its jump from where it was.
 * The error reaches the user unchanged, with its class, as if there were no C code in between. */
typedef struct {
    SEXP token;  /* where R keeps the interrupted jump */
    int stopped; /* true if there is one */
} r_calls;

/* One call  f(x, extra), whose result, `size` doubles, goes to `out`.  The function f is always a wrapper written
 * in this package, which has already checked what the function of the user returned.
 * extra is the vector d if there is one, the integer `index` if it is not negative, otherwise NULL. */
typedef struct {
    SEXP f;
    const double *x, *d;
    R_xlen_t nx, nd, size;
    int index;
    double *out;
} r_call;

static SEXP real_copy(const double *x, R_xlen_t n) {
    SEXP copy = allocVector(REALSXP, n);
    if (n > 0) memcpy(REAL(copy), x, (size_t)n * sizeof(double));
    return copy;
}

static SEXP evaluate(void *data) {
    const r_call *c = (const r_call *)data;
    SEXP x = PROTECT(real_copy(c->x, c->nx));
    SEXP extra = PROTECT(c->d ? real_copy(c->d, c->nd) : c->index >= 0 ? ScalarInteger(c->index) : R_NilValue);
    SEXP call = PROTECT(lang3(c->f, x, extra));
    SEXP value = PROTECT(eval(call, R_GlobalEnv));
    if (TYPEOF(value) != REALSXP || XLENGTH(value) != c->size) error("abspack: internal error in a callback");
    if (c->size > 0) memcpy(c->out, REAL(value), (size_t)c->size * sizeof(double));
    UNPROTECT(4);
    return R_NilValue;
}

static void stop_jump(void *data, Rboolean jump) {
    if (jump) longjmp(*(jmp_buf *)data, 1);
}

/* Returns 0, or 1 to ask the library to stop. */
static int call_r(r_calls *calls, r_call *c) {
    jmp_buf here;
    if (setjmp(here)) {
        calls->stopped = 1;
        return 1;
    }
    R_UnwindProtect(evaluate, c, stop_jump, &here, calls->token);
    return 0;
}

/* To be called right after the function of the library. */
static void finish_jump(r_calls *calls) {
    if (calls->stopped) R_ContinueUnwind(calls->token);
}

/* ---- iterative methods --------------------------------------------------------------------------- */

typedef struct {
    r_calls calls;
    SEXP f; /* f(x, 0) = A x,  f(x, 1) = A'x */
    absp_int m, n;
} product_data;

static int call_product(int transposed, const double *x, double *y, void *data) {
    product_data *p = (product_data *)data;
    r_call c = {p->f, x, NULL, (R_xlen_t)(transposed ? p->m : p->n), 0, (R_xlen_t)(transposed ? p->n : p->m),
                transposed ? 1 : 0, y};
    return call_r(&p->calls, &c);
}

/* A is a list of as_rows() or, if m and n are not NULL, a function.  max_iter must be positive: it gives the size of
 * the history. */
static SEXP bind_krylov(SEXP method, SEXP A_r, SEXP m, SEXP n, SEXP b, SEXP tol, SEXP max_iter, SEXP restart) {
    const int steps = asInteger(max_iter), matrix = isNull(m);
    sparse_rows A = {0, 0, NULL, NULL, NULL};
    if (matrix) A = as_sparse_rows(A_r);
    else A.m = asInteger(m), A.n = asInteger(n);
    SEXP x = PROTECT(nan_vector((R_xlen_t)A.n)), history = PROTECT(nan_vector((R_xlen_t)steps + 1));
    absp_int iterations = 0;
    double residual = R_NaN;
    int status;
    if (matrix) {
        status = absp_dsparse_krylov(asInteger(method), A.m, A.n, A.row_ptr, A.col, A.val, REAL(b), asReal(tol), steps,
                                     asInteger(restart), REAL(x), &iterations, &residual, REAL(history));
    } else {
        product_data p = {{PROTECT(R_MakeUnwindCont()), 0}, A_r, A.m, A.n};
        status = absp_dkrylov(asInteger(method), A.m, A.n, call_product, &p, REAL(b), asReal(tol), steps,
                              asInteger(restart), REAL(x), &iterations, &residual, REAL(history));
        finish_jump(&p.calls);
        UNPROTECT(1);
    }
    const char *names[] = {"x", "iterations", "residual", "history", NULL};
    SEXP iterations_r = PROTECT(count(iterations)), residual_r = PROTECT(ScalarReal(residual));
    SEXP results[] = {x, iterations_r, residual_r, history};
    SEXP list = answer(status, names, results);
    UNPROTECT(4);
    return list;
}

/* ---- band matrix, one row at a time ----------------------------------------------------------------- */

typedef struct {
    r_calls calls;
    SEXP f; /* f(NULL, i) = row i, counted from 1: n numbers */
    absp_int n;
} rows_data;

static int call_row(absp_int i, double *a, void *data) {
    rows_data *r = (rows_data *)data;
    r_call c = {r->f, NULL, NULL, 0, 0, (R_xlen_t)r->n, (int)i + 1, a};
    return call_r(&r->calls, &c);
}

static SEXP bind_banded_rows(SEXP f, SEXP b, SEXP n_r, SEXP kl, SEXP ku, SEXP q, SEXP p, SEXP dep_tol, SEXP res_tol) {
    const absp_int m = XLENGTH(b), n = asInteger(n_r);
    SEXP x = PROTECT(nan_vector((R_xlen_t)n));
    rows_data r = {{PROTECT(R_MakeUnwindCont()), 0}, f, n};
    absp_int rank = 0;
    const int status = absp_dbanded_rows(m, n, asInteger(kl), asInteger(ku), asInteger(q), asInteger(p), call_row, &r, REAL(b),
                                         asReal(dep_tol), asReal(res_tol), REAL(x), &rank);
    finish_jump(&r.calls);
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(3);
    return list;
}

/* ---- nonlinear problems -------------------------------------------------------------------------- */

typedef struct {
    r_calls calls;
    SEXP f, jacobian; /* f(x, i): equation i, counted from 1, or all of them if i is 0.  The same for its derivatives. */
    absp_int n;
} equations_data;

static int call_values(absp_int i, const double *x, double *out, void *data) {
    equations_data *e = (equations_data *)data;
    r_call c = {e->f, x, NULL, (R_xlen_t)e->n, 0, i < 0 ? (R_xlen_t)e->n : 1, (int)i + 1, out};
    return call_r(&e->calls, &c);
}

static int call_jacobian(absp_int i, const double *x, double *out, void *data) {
    equations_data *e = (equations_data *)data;
    const R_xlen_t n = (R_xlen_t)e->n;
    r_call c = {e->jacobian, x, NULL, n, 0, i < 0 ? n * n : n, (int)i + 1, out};
    return call_r(&e->calls, &c);
}

static SEXP bind_nonlinear(SEXP method, SEXP whole, SEXP f, SEXP jacobian, SEXP x0, SEXP safeguards, SEXP tol,
                           SEXP max_iter) {
    const absp_int n = XLENGTH(x0);
    SEXP x = PROTECT(nan_vector((R_xlen_t)n));
    equations_data e = {{PROTECT(R_MakeUnwindCont()), 0}, f, jacobian, n};
    double residual = R_NaN;
    absp_int iterations = 0, evaluations = 0;
    const int status = absp_dnonlinear(asInteger(method), n, asLogical(whole) ? 1 : 0, call_values,
                                       isNull(jacobian) ? NULL : call_jacobian, &e, REAL(x0),
                                       asLogical(safeguards) ? 1 : 0, asReal(tol), asInteger(max_iter), REAL(x),
                                       &residual, &iterations, &evaluations);
    finish_jump(&e.calls);
    const char *names[] = {"x", "residual", "iterations", "evaluations", NULL};
    SEXP residual_r = PROTECT(ScalarReal(residual)), iterations_r = PROTECT(count(iterations));
    SEXP evaluations_r = PROTECT(count(evaluations));
    SEXP results[] = {x, residual_r, iterations_r, evaluations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(5);
    return list;
}

typedef struct {
    r_calls calls;
    SEXP f; /* f(x, NULL): the values;  f(x, d): the product of their derivatives and the vector d */
    absp_int m, n;
} residuals_data;

static int call_residuals(const double *x, const double *d, double *out, void *data) {
    residuals_data *r = (residuals_data *)data;
    r_call c = {r->f, x, d, (R_xlen_t)r->n, (R_xlen_t)r->n, (R_xlen_t)r->m, -1, out};
    return call_r(&r->calls, &c);
}

static SEXP bind_nonlinear_lstsq(SEXP method, SEXP m, SEXP f, SEXP derivatives, SEXP x0, SEXP tol, SEXP max_iter) {
    const absp_int n = XLENGTH(x0);
    SEXP x = PROTECT(nan_vector((R_xlen_t)n));
    residuals_data r = {{PROTECT(R_MakeUnwindCont()), 0}, f, asInteger(m), n};
    double sum = R_NaN;
    absp_int iterations = 0, evaluations = 0;
    const int status = absp_dnonlinear_lstsq(asInteger(method), r.m, n, call_residuals, asLogical(derivatives) ? 1 : 0, &r,
                                             REAL(x0), asReal(tol), asInteger(max_iter), REAL(x), &sum, &iterations,
                                             &evaluations);
    finish_jump(&r.calls);
    const char *names[] = {"x", "sum_squares", "iterations", "evaluations", NULL};
    SEXP sum_r = PROTECT(ScalarReal(sum)), iterations_r = PROTECT(count(iterations));
    SEXP evaluations_r = PROTECT(count(evaluations));
    SEXP results[] = {x, sum_r, iterations_r, evaluations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(5);
    return list;
}

typedef struct {
    r_calls calls;
    SEXP f, gradient; /* f(x, NULL): one number;  gradient(x, NULL): n numbers */
    absp_int n;
} objective_data;

static int call_objective(const double *x, double *f, double *gradient, void *data) {
    objective_data *o = (objective_data *)data;
    const R_xlen_t n = (R_xlen_t)o->n;
    r_call value = {o->f, x, NULL, n, 0, 1, -1, f};
    if (call_r(&o->calls, &value)) return 1;
    if (!gradient) return 0;
    if (!R_FINITE(*f)) { /* not defined here: the library does not use the gradient, and the user's function might fail */
        for (R_xlen_t i = 0; i < n; ++i) gradient[i] = R_NaN;
        return 0;
    }
    r_call slope = {o->gradient, x, NULL, n, 0, n, -1, gradient};
    return call_r(&o->calls, &slope);
}

static SEXP bind_minimize(SEXP f, SEXP gradient, SEXP A, SEXP b, SEXP C, SEXP d, SEXP x0, SEXP tol, SEXP max_iter) {
    const absp_int n = XLENGTH(x0);
    const int m = nrows(A), k = nrows(C);
    SEXP x = PROTECT(nan_vector((R_xlen_t)n)), y = PROTECT(nan_vector(m)), z = PROTECT(nan_vector(k));
    objective_data o = {{PROTECT(R_MakeUnwindCont()), 0}, f, gradient, n};
    double value = R_NaN;
    absp_int iterations = 0, evaluations = 0;
    const int status = absp_dminimize(n, m, k, call_objective, isNull(gradient) ? 0 : 1, &o, REAL(A), leading(m), REAL(b),
                                      REAL(C), leading(k), REAL(d), REAL(x0), asReal(tol), asInteger(max_iter), REAL(x),
                                      REAL(y), REAL(z), &value, &iterations, &evaluations);
    finish_jump(&o.calls);
    const char *names[] = {"x", "y", "z", "value", "iterations", "evaluations", NULL};
    SEXP value_r = PROTECT(ScalarReal(value)), iterations_r = PROTECT(count(iterations));
    SEXP evaluations_r = PROTECT(count(evaluations));
    SEXP results[] = {x, y, z, value_r, iterations_r, evaluations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(7);
    return list;
}

/* The values of the matrix `pattern` are not used. */
static SEXP bind_sparse_minimize(SEXP method, SEXP pattern, SEXP f, SEXP gradient, SEXP x0, SEXP tol, SEXP max_iter) {
    const sparse_rows P = as_sparse_rows(pattern);
    SEXP x = PROTECT(nan_vector((R_xlen_t)P.n)), slope = PROTECT(nan_vector((R_xlen_t)P.n));
    objective_data o = {{PROTECT(R_MakeUnwindCont()), 0}, f, gradient, P.n};
    double value = R_NaN;
    absp_int iterations = 0, evaluations = 0;
    const int status = absp_dsparse_minimize(asInteger(method), P.n, P.row_ptr, P.col, call_objective, &o, REAL(x0),
                                             asReal(tol), asInteger(max_iter), REAL(x), &value, REAL(slope), &iterations,
                                             &evaluations);
    finish_jump(&o.calls);
    const char *names[] = {"x", "value", "gradient", "iterations", "evaluations", NULL};
    SEXP value_r = PROTECT(ScalarReal(value)), iterations_r = PROTECT(count(iterations));
    SEXP evaluations_r = PROTECT(count(evaluations));
    SEXP results[] = {x, value_r, slope, iterations_r, evaluations_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(6);
    return list;
}

/* ---- equations arriving one at a time ------------------------------------------------------------ */

/* Called by R when the stream is no longer reachable. */
static void release_stream(SEXP pointer) {
    absp_dstream_free((absp_dstream *)R_ExternalPtrAddr(pointer));
    R_ClearExternalPtr(pointer);
}

/* The address is lost when a session is saved and loaded again: the memory of the library is not saved. */
static absp_dstream *stream_of(SEXP pointer) {
    absp_dstream *stream = (absp_dstream *)R_ExternalPtrAddr(pointer);
    if (!stream) error("this stream was saved or copied from another R session, and cannot be used: create it again");
    return stream;
}

static SEXP bind_stream_create(SEXP kind, SEXP n, SEXP dep_tol, SEXP res_tol) {
    /* The R object comes first: if R runs out of memory there is nothing to release yet. */
    SEXP pointer = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(pointer, release_stream, TRUE);
    absp_dstream *stream = NULL;
    const int status = absp_dstream_create(asInteger(kind), asInteger(n), asReal(dep_tol), asReal(res_tol), &stream);
    if (status == ABSP_OK) R_SetExternalPtrAddr(pointer, stream);
    const char *names[] = {"pointer", NULL};
    SEXP results[] = {pointer};
    SEXP list = answer(status, names, results);
    UNPROTECT(1);
    return list;
}

static SEXP bind_stream_add(SEXP pointer, SEXP a, SEXP beta) {
    int added = 0;
    const int status = absp_dstream_add(stream_of(pointer), REAL(a), 1, asReal(beta), &added);
    const char *names[] = {"added", NULL};
    SEXP added_r = PROTECT(ScalarLogical(added));
    SEXP results[] = {added_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(1);
    return list;
}

static SEXP bind_stream_solution(SEXP pointer, SEXP n) {
    absp_dstream *stream = stream_of(pointer);
    SEXP x = PROTECT(nan_vector(asInteger(n)));
    absp_int rank = 0;
    const int status = absp_dstream_solution(stream, REAL(x), &rank);
    const char *names[] = {"x", "rank", NULL};
    SEXP rank_r = PROTECT(count(rank));
    SEXP results[] = {x, rank_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(2);
    return list;
}

static SEXP bind_stream_nullspace(SEXP pointer, SEXP n) {
    absp_dstream *stream = stream_of(pointer);
    SEXP Z = PROTECT(nan_matrix(asInteger(n), asInteger(n)));
    const int status = absp_dstream_nullspace(stream, REAL(Z), leading(asInteger(n)));
    const char *names[] = {"Z", NULL};
    SEXP results[] = {Z};
    SEXP list = answer(status, names, results);
    UNPROTECT(1);
    return list;
}

/* i counts from 0, as in the library. */
static SEXP bind_stream_remove(SEXP pointer, SEXP i) {
    const int status = absp_dstream_remove(stream_of(pointer), asInteger(i));
    const char *names[] = {NULL};
    return answer(status, names, NULL);
}

/* removed counts from 0, and is -1 if no equation was removed. */
static SEXP bind_stream_rank_one(SEXP pointer, SEXP u, SEXP v) {
    absp_int removed = -1;
    const int status = absp_dstream_rank_one(stream_of(pointer), REAL(u), REAL(v), &removed);
    const char *names[] = {"removed", NULL};
    SEXP removed_r = PROTECT(count(removed));
    SEXP results[] = {removed_r};
    SEXP list = answer(status, names, results);
    UNPROTECT(1);
    return list;
}

static SEXP bind_stream_set_rhs(SEXP pointer, SEXP b) {
    const int status = absp_dstream_set_rhs(stream_of(pointer), REAL(b));
    const char *names[] = {NULL};
    return answer(status, names, NULL);
}

/* ---- integers ------------------------------------------------------------------------------------ */

/* Up to this size every integer is represented exactly by a double. */
#define LARGEST_EXACT INT64_C(9007199254740992) /* 2^53 */

static void release_integers(SEXP pointer) {
    absp_integers_free((absp_integers *)R_ExternalPtrAddr(pointer));
    R_ClearExternalPtr(pointer);
}

/* Empty place for a matrix of integers of the library, released by R. */
static SEXP new_integers(void) {
    SEXP pointer = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(pointer, release_integers, TRUE);
    UNPROTECT(1);
    return pointer;
}

/* 64-bit copy of the numbers of x: doubles, already checked in R to be whole and not above 2^53, or texts.
 * The memory is released by R at the end of .Call. */
static int64_t *as_int64(SEXP x, const char *name) {
    const R_xlen_t size = XLENGTH(x);
    int64_t *v = (int64_t *)R_alloc(size > 0 ? (size_t)size : 1, sizeof(int64_t));
    for (R_xlen_t i = 0; i < size; ++i) {
        if (TYPEOF(x) == REALSXP) {
            v[i] = (int64_t)REAL(x)[i];
        } else {
            errno = 0;
            v[i] = (int64_t)strtoll(CHAR(STRING_ELT(x, i)), NULL, 10);
            if (errno == ERANGE) error("%s has entries that do not fit in 64 bits", name);
        }
    }
    return v;
}

/* R matrix with the same numbers: doubles if all of them are exact, otherwise texts with all the digits. */
static SEXP from_integers(SEXP pointer) {
    const absp_integers *M = (const absp_integers *)R_ExternalPtrAddr(pointer);
    if (!M) return R_NilValue; /* no solution */
    absp_int rows = 0, columns = 0;
    absp_integers_size(M, &rows, &columns);
    const absp_int size = rows * columns;
    int64_t *v = (int64_t *)R_alloc(size > 0 ? (size_t)size : 1, sizeof(int64_t));
    int exact = absp_integers_get(M, v, leading(rows)) == ABSP_OK;
    for (absp_int i = 0; exact && i < size; ++i) exact = v[i] >= -LARGEST_EXACT && v[i] <= LARGEST_EXACT;
    SEXP result = PROTECT(allocMatrix(exact ? REALSXP : STRSXP, (int)rows, (int)columns));
    if (exact) {
        for (absp_int i = 0; i < size; ++i) REAL(result)[i] = (double)v[i];
    } else {
        for (absp_int j = 0; j < columns; ++j)
            for (absp_int i = 0; i < rows; ++i) {
                absp_int length = 0;
                absp_integers_text(M, i, j, NULL, 0, &length);
                const void *mark = vmaxget();
                char *text = R_alloc((size_t)length + 1, 1);
                if (absp_integers_text(M, i, j, text, length + 1, NULL) != ABSP_OK)
                    error("abspack: an integer could not be read");
                SET_STRING_ELT(result, i + j * rows, mkChar(text));
                vmaxset(mark);
            }
    }
    UNPROTECT(1);
    return result;
}

static SEXP bind_isolve(SEXP A, SEXP b, SEXP reduction) {
    const int m = nrows(A), n = ncols(A);
    const int64_t *Ai = as_int64(A, "A"), *bi = as_int64(b, "b");
    SEXP xp = PROTECT(new_integers()), Np = PROTECT(new_integers());
    absp_integers *x = NULL, *N = NULL;
    absp_int rank = 0, equation = -1;
    const int status = absp_isolve(m, n, Ai, leading(m), bi, asInteger(reduction), &x, &N, &rank, &equation);
    R_SetExternalPtrAddr(xp, x);
    R_SetExternalPtrAddr(Np, N);
    const char *names[] = {"rank", "equation", "x", "nullspace", NULL};
    SEXP rank_r = PROTECT(count(rank)), equation_r = PROTECT(count(equation));
    SEXP results[] = {rank_r, equation_r, R_NilValue, R_NilValue};
    SEXP list = PROTECT(answer(status, names, results)); /* first of all, because it reads the message */
    SET_VECTOR_ELT(list, 4, from_integers(xp));
    SET_VECTOR_ELT(list, 5, from_integers(Np));
    release_integers(xp); /* these may be large: do not wait for the garbage collector */
    release_integers(Np);
    UNPROTECT(5);
    return list;
}

/* pivot_rows count from 0, as in the library. */
static SEXP bind_hermite(SEXP A, SEXP reduction) {
    const int m = nrows(A), n = ncols(A);
    const int64_t *Ai = as_int64(A, "A");
    absp_int *pivots = (absp_int *)R_alloc((size_t)leading(m), sizeof(absp_int));
    SEXP Lp = PROTECT(new_integers()), Up = PROTECT(new_integers());
    absp_integers *L = NULL, *U = NULL;
    absp_int rank = 0;
    const int status = absp_ihermite(m, n, Ai, leading(m), asInteger(reduction), &L, &U, &rank, pivots);
    R_SetExternalPtrAddr(Lp, L);
    R_SetExternalPtrAddr(Up, U);
    const char *names[] = {"rank", "pivot_rows", "L", "U", NULL};
    SEXP rank_r = PROTECT(count(rank)), pivots_r = PROTECT(allocVector(INTSXP, status == ABSP_OK ? rank : 0));
    for (R_xlen_t i = 0; i < XLENGTH(pivots_r); ++i) INTEGER(pivots_r)[i] = (int)pivots[i];
    SEXP results[] = {rank_r, pivots_r, R_NilValue, R_NilValue};
    SEXP list = PROTECT(answer(status, names, results));
    SET_VECTOR_ELT(list, 4, from_integers(Lp));
    SET_VECTOR_ELT(list, 5, from_integers(Up));
    release_integers(Lp);
    release_integers(Up);
    UNPROTECT(5);
    return list;
}

static SEXP bind_iinequalities(SEXP A, SEXP b, SEXP reduction, SEXP max_points) {
    const int m = nrows(A), n = ncols(A);
    const int64_t *Ai = as_int64(A, "A"), *bi = as_int64(b, "b");
    SEXP Xp = PROTECT(new_integers()), Mp = PROTECT(new_integers()), Np = PROTECT(new_integers());
    absp_integers *X = NULL, *M = NULL, *N = NULL;
    int complete = 0;
    const int status = absp_iinequalities(m, n, Ai, leading(m), bi, asInteger(reduction), asInteger(max_points), &X, &M, &N,
                                          &complete);
    R_SetExternalPtrAddr(Xp, X);
    R_SetExternalPtrAddr(Mp, M);
    R_SetExternalPtrAddr(Np, N);
    const char *names[] = {"complete", "points", "steps", "nullspace", NULL};
    SEXP complete_r = PROTECT(ScalarLogical(complete));
    SEXP results[] = {complete_r, R_NilValue, R_NilValue, R_NilValue};
    SEXP list = PROTECT(answer(status, names, results));
    SET_VECTOR_ELT(list, 3, from_integers(Xp));
    SET_VECTOR_ELT(list, 4, from_integers(Mp));
    SET_VECTOR_ELT(list, 5, from_integers(Np));
    release_integers(Xp);
    release_integers(Mp);
    release_integers(Np);
    UNPROTECT(5);
    return list;
}

static SEXP bind_ilp(SEXP A, SEXP b, SEXP c, SEXP max_steps) {
    const int m = nrows(A), n = ncols(A);
    const int64_t *Ai = as_int64(A, "A"), *bi = as_int64(b, "b"), *ci = as_int64(c, "c");
    absp_integers *found[4] = {NULL, NULL, NULL, NULL}; /* x, value, ray, bound */
    SEXP pointers[4];
    for (int i = 0; i < 4; ++i) pointers[i] = PROTECT(new_integers());
    const int status = absp_ilp(m, n, ci, Ai, leading(m), bi, asInteger(max_steps), &found[0], &found[1], &found[2],
                                &found[3]);
    for (int i = 0; i < 4; ++i) R_SetExternalPtrAddr(pointers[i], found[i]);
    const char *names[] = {"x", "value", "ray", "bound", NULL};
    SEXP results[] = {R_NilValue, R_NilValue, R_NilValue, R_NilValue};
    SEXP list = PROTECT(answer(status, names, results));
    for (int i = 0; i < 4; ++i) {
        SET_VECTOR_ELT(list, i + 2, from_integers(pointers[i])); /* NULL for those that the library did not create */
        release_integers(pointers[i]);
    }
    UNPROTECT(5);
    return list;
}

/* ---- registration ------------------------------------------------------------------------------- */

#define ENTRY(name, arguments) {#name, (DL_FUNC)&name, arguments}
static const R_CallMethodDef entries[] = {
    ENTRY(bind_info, 0),
    ENTRY(bind_system, 5),
    ENTRY(bind_complex_system, 5),
    ENTRY(bind_nullspace, 3),
    ENTRY(bind_kkt, 6),
    ENTRY(bind_qp, 9),
    ENTRY(bind_qp_create, 6),
    ENTRY(bind_qp_next, 4),
    ENTRY(bind_feasible, 7),
    ENTRY(bind_lp, 6),
    ENTRY(bind_stochastic, 9),
    ENTRY(bind_sparse_solve, 5),
    ENTRY(bind_sparse_lstsq, 3),
    ENTRY(bind_sparse_minnorm, 4),
    ENTRY(bind_banded_solve, 8),
    ENTRY(bind_banded_rows, 9),
    ENTRY(bind_sparse_kkt, 7),
    ENTRY(bind_sparse_secant, 5),
    ENTRY(bind_krylov, 8),
    ENTRY(bind_nonlinear, 8),
    ENTRY(bind_nonlinear_lstsq, 7),
    ENTRY(bind_minimize, 9),
    ENTRY(bind_sparse_minimize, 7),
    ENTRY(bind_stream_create, 4),
    ENTRY(bind_stream_add, 3),
    ENTRY(bind_stream_solution, 2),
    ENTRY(bind_stream_nullspace, 2),
    ENTRY(bind_stream_remove, 2),
    ENTRY(bind_stream_rank_one, 3),
    ENTRY(bind_stream_set_rhs, 2),
    ENTRY(bind_isolve, 3),
    ENTRY(bind_hermite, 2),
    ENTRY(bind_iinequalities, 4),
    ENTRY(bind_ilp, 4),
    {NULL, NULL, 0}
};

void R_init_abspack(DllInfo *dll) {
    R_registerRoutines(dll, NULL, entries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE); /* only the functions listed above can be called, */
    R_forceSymbols(dll, TRUE);       /* and only through the objects that R creates for them */
}
