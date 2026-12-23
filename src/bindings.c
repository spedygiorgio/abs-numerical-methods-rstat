/* bindings.c - calls the C interface of ABSPACK (core/include/abspack.h) from R.
 *
 * Division of the work: the R functions check the arguments, convert them to matrices and vectors of
 * doubles of the right size, and turn the status into an R error; here there are only the calls.
 *
 * Every function that solves a problem returns a list whose first two elements are
 *     status    the integer returned by the library (0 = success)
 *     message   the explanation of a status different from 0, otherwise ""
 * followed by the results.  No R error is raised while the library is at work, so nothing is left allocated.
 *
 * R stores matrices by columns, as ABSPACK does: no copy is needed.
 */
#include <inttypes.h>
#include <math.h>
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

/* Rank of A and, if `basis` is true, an n x n matrix whose first n - rank columns are the basis. */
static SEXP bind_nullspace(SEXP A, SEXP dep_tol, SEXP basis) {
    const int m = nrows(A), n = ncols(A);
    SEXP Z = PROTECT(asLogical(basis) ? nan_matrix(n, n) : R_NilValue);
    absp_int rank = 0;
    const int status = absp_dnullspace(m, n, REAL(A), leading(m), asReal(dep_tol),
                                       isNull(Z) ? NULL : REAL(Z), leading(n), &rank);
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

/* ---- registration ------------------------------------------------------------------------------- */

#define ENTRY(name, arguments) {#name, (DL_FUNC)&name, arguments}
static const R_CallMethodDef entries[] = {
    ENTRY(bind_info, 0),
    ENTRY(bind_system, 5),
    ENTRY(bind_nullspace, 3),
    ENTRY(bind_kkt, 6),
    ENTRY(bind_qp, 9),
    ENTRY(bind_feasible, 7),
    ENTRY(bind_lp, 6),
    ENTRY(bind_stochastic, 9),
    ENTRY(bind_stream_create, 4),
    ENTRY(bind_stream_add, 3),
    ENTRY(bind_stream_solution, 2),
    ENTRY(bind_stream_nullspace, 2),
    ENTRY(bind_stream_remove, 2),
    ENTRY(bind_stream_rank_one, 3),
    ENTRY(bind_stream_set_rhs, 2),
    ENTRY(bind_isolve, 3),
    ENTRY(bind_hermite, 2),
    {NULL, NULL, 0}
};

void R_init_abspack(DllInfo *dll) {
    R_registerRoutines(dll, NULL, entries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE); /* only the functions listed above can be called, */
    R_forceSymbols(dll, TRUE);       /* and only through the objects that R creates for them */
}
