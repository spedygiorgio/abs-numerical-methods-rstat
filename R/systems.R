# Linear systems, least squares, null space and rank.

# Common part of the four functions below.  `method` is the number used in bind_system (src/bindings.c).
solve_system <- function(method, A, b, dep_tol = NULL, res_tol = NULL) {
  unknowns <- colnames(A)
  sides <- colnames(b)
  complex <- method != 3L && any_complex(A, b)
  A <- as_real_matrix(A, "A", complex = complex)
  # A vector is treated as a matrix of one column, and x is returned as a vector.
  one <- length(dim(b)) != 2L
  B <- if (one) {
    matrix(as_real_vector(b, "b", nrow(A), complex), nrow(A), 1L)
  } else {
    as_real_matrix(b, "b", rows = nrow(A), complex = complex)
  }
  dep_tol <- as_tolerance(dep_tol, "dep_tol")
  res_tol <- as_tolerance(res_tol, "res_tol")
  answer <- if (complex) {
    .Call(bind_complex_system, method, A, B, dep_tol, res_tol)
  } else {
    .Call(bind_system, method, A, B, dep_tol, res_tol)
  }
  x <- answer$x
  if (one) dim(x) <- NULL else if (!is.null(sides)) colnames(x) <- sides
  result <- list(x = with_names(x, unknowns), rank = answer$rank)
  if (method == 3L) result$change <- answer$change
  check_status(answer, result)
  result
}

#' Linear systems of any shape and rank
#'
#' `absp_solve()` solves `A x = b` with the implicit LX algorithm. `absp_minnorm()` chooses, when there are many
#' solutions, the one of minimum Euclidean norm (modified Huang algorithm). When the solution is unique the two
#' functions agree and `absp_solve()` is faster.
#'
#' Unlike in [solve()], a rectangular or singular matrix is not an error. When the system has many solutions,
#' `absp_solve()` returns a *basic* one, with at least `n - rank` zeros. If you expect a unique solution, check
#' that `rank` equals the number of unknowns.
#'
#' `A` and `b` may be complex, here and in [absp_lstsq()] and [absp_nullspace()]. If one of them is, so is `x`.
#'
#' @param A Matrix with `m` rows (equations) and `n` columns (unknowns).
#' @param b Right-hand side: a vector of `m` elements, or a matrix with one right-hand side per column.
#' @param dep_tol An equation counts as dependent on the previous ones when its new part is smaller than
#'   `dep_tol` times its norm. The default, `NULL`, is `1e-11`. A matrix with a condition number above about
#'   `1e12` may then be declared rank deficient: if you know that it has full rank, pass a smaller value,
#'   such as `1e-14`.
#' @param res_tol A dependent equation `a'x = beta` counts as satisfied when
#'   `|a'x - beta| <= res_tol * (|beta| + ||a|| ||x||)`. The default, `NULL`, is `1e-8`.
#'
#' @return A list with elements
#'   \item{x}{the solution, a vector or a matrix like `b`; it takes the names of the columns of `A`}
#'   \item{rank}{numerical rank of `A`; the solution is unique only if it equals `n`}
#'
#' @section Errors:
#' `absp_incompatible`: the equations contradict each other, for at least one right-hand side. The `result` of
#' the error satisfies only the independent equations selected by the algorithm. For a best fit use
#' [absp_lstsq()]. See [absp_errors].
#'
#' @seealso [absp_nullspace()] for all the other solutions, [absp_stream()] for equations that arrive one at
#'   a time.
#' @examples
#' absp_solve(rbind(c(2, 1), c(1, -1)), c(5, 1))
#'
#' # One equation in three unknowns
#' A <- rbind(c(1, 1, 1))
#' absp_solve(A, 3)$x # a basic solution
#' absp_minnorm(A, 3)$x # the shortest solution
#' @export
absp_solve <- function(A, b, dep_tol = NULL, res_tol = NULL) solve_system(0L, A, b, dep_tol, res_tol)

#' @rdname absp_solve
#' @export
absp_minnorm <- function(A, b, dep_tol = NULL, res_tol = NULL) solve_system(1L, A, b, dep_tol, res_tol)

#' Least squares
#'
#' Minimises `||A x - b||` for every column of `b`, for any shape and rank. When the minimiser is not unique,
#' the one of minimum norm is returned.
#'
#' The columns of `A` are examined in the given order, without pivoting: when the rank is not clear-cut, the
#' singular values ([svd()]) are a safer judge. No column of ones is added: see the example.
#'
#' @inheritParams absp_solve
#' @param dep_tol As in [absp_solve()], but it refers to the *columns* of `A`.
#' @return A list with elements `x` and `rank`, as in [absp_solve()].
#' @seealso [absp_lstsq_refined()] for ill-conditioned matrices.
#' @examples
#' # A straight line, as lm(dist ~ speed, data = cars)
#' absp_lstsq(cbind(intercept = 1, speed = cars$speed), cars$dist)$x
#' @export
absp_lstsq <- function(A, b, dep_tol = NULL) solve_system(2L, A, b, dep_tol)

#' Least squares and linear systems correct to about 15 digits
#'
#' As [absp_lstsq()], for a matrix of full rank. The error of the other functions, like that of [solve()] and
#' [qr.solve()], grows with the condition number of `A`. Here the solution is corrected with residuals computed
#' in twice the working precision (iterative refinement), and stays accurate up to a condition number of about
#' `1e14`. A square matrix gives the solution of `A x = b`; with fewer rows than columns `x` has minimum norm.
#' Real numbers only.
#'
#' The digits are correct *for the numbers stored in* `A` *and* `b`. If these are measurements, or if they were
#' rounded, the error that this causes in `x` remains.
#'
#' @inheritParams absp_solve
#' @param dep_tol As in [absp_lstsq()], but the default is about `1e-14`, because the matrix is supposed to have
#'   full rank.
#' @return A list with elements `x` and `rank`, as in [absp_solve()], and `change`: the size of the first
#'   correction relative to `x`, one number per right-hand side. It estimates the error that [absp_lstsq()] makes.
#' @section Errors:
#' `absp_not_converged`: the matrix does not have full rank, or is too ill conditioned. In the `result` of the
#' error, `x` has the accuracy of [absp_lstsq()]; if the rank is deficient `change` is `NaN`. See [absp_errors].
#' @examples
#' # The Hilbert matrix of order 8 times 360360 has integer entries; condition number 1.5e10
#' A <- 360360 / outer(1:8, 1:8, function(i, j) i + j - 1)
#' b <- A %*% rep(1, 8)
#' max(abs(solve(A, b, tol = 0) - 1))
#' max(abs(absp_lstsq_refined(A, b)$x - 1))
#' @export
absp_lstsq_refined <- function(A, b, dep_tol = NULL) solve_system(3L, A, b, dep_tol)

#' Null space and rank of a matrix
#'
#' `absp_nullspace()` gives a basis of the null space: a matrix `Z` with `n - rank` columns such that `A Z = 0`.
#' All the solutions of `A x = b` are `absp_solve(A, b)$x + Z %*% t`, for any vector `t`. The basis is not
#' orthogonal: it contains an identity matrix in the rows of the unknowns that can be chosen freely.
#'
#' `absp_rank()` gives the numerical rank, as found by the implicit LX algorithm. For a complex matrix nothing is
#' conjugated in `A Z = 0`.
#'
#' @inheritParams absp_solve
#' @return A matrix with `n` rows, possibly with no columns, and an integer.
#' @examples
#' A <- rbind(c(1, 1, 1), c(1, -1, 0), c(2, 0, 1))
#' absp_rank(A)
#' Z <- absp_nullspace(A)
#' A %*% Z
#' @export
absp_nullspace <- function(A, dep_tol = NULL) {
  unknowns <- colnames(A)
  A <- as_real_matrix(A, "A", complex = any_complex(A))
  answer <- .Call(bind_nullspace, A, as_tolerance(dep_tol, "dep_tol"), TRUE)
  check_status(answer)
  # The C function wants room for n columns, although it writes only n - rank of them.
  with_names(answer$Z[, seq_len(ncol(A) - answer$rank), drop = FALSE], unknowns)
}

#' @rdname absp_nullspace
#' @export
absp_rank <- function(A, dep_tol = NULL) {
  answer <- .Call(bind_nullspace, as_real_matrix(A, "A", complex = any_complex(A)), as_tolerance(dep_tol, "dep_tol"), FALSE)
  check_status(answer)
  answer$rank
}
