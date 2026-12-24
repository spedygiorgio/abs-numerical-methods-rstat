# Systems of equations in integers.  Everything here is exact: no tolerance and no overflow.

reductions <- c("each step", "at end", "never") # ABSP_REDUCE_EACH_STEP, _AT_END, _NEVER, in this order

as_reduction <- function(reduction) {
  code <- if (is.character(reduction) && length(reduction) == 1L) match(reduction, reductions) else NA
  if (is.na(code)) wrong("reduction must be one of %s", paste0("\"", reductions, "\"", collapse = ", "))
  code - 1L
}

as_whole_matrix <- function(A) {
  if (is.data.frame(A)) A <- as.matrix(A)
  if (length(dim(A)) != 2L || isS4(A)) wrong("A must be a matrix")
  as_whole(A, "A")
}

#' All the integer solutions of a linear system
#'
#' Finds all the **integer** solutions of `A x = b` with the integer ABS method. Rounding a real solution does not
#' work: `2 x = 3` has a real solution and no integer one, and `6 x + 10 y = 4` has infinitely many of both.
#'
#' @section Large numbers:
#' The results are exact, whatever their size. They are ordinary numbers when all of them are at most `2^53`,
#' the largest size at which R represents every integer. Otherwise the whole matrix contains **texts** with all the
#' digits, which `gmp::as.bigz()` turns into numbers. Products of large numbers computed by R are rounded without a
#' warning: use the package gmp for them.
#'
#' Entries of `A` and `b` above `2^53` can be given as texts too, up to 64 bits.
#'
#' @param A Matrix of whole numbers, of any shape and rank.
#' @param b Vector of whole numbers, one per row of `A`.
#' @param reduction When the null-space basis is replaced by an equivalent one with short vectors (LLL algorithm):
#'   `"each step"`, `"at end"` or `"never"`. The first keeps all the numbers small. The last is the ABS method alone:
#'   faster on small problems, but its numbers grow quickly with the size. The solutions are equivalent, not
#'   identical.
#' @return A list with elements
#'   \item{x}{one integer solution}
#'   \item{nullspace}{basis of the integer null space, a matrix `N` with `n - rank` columns: the integer solutions are
#'     exactly `x + N %*% q`, for every vector `q` of integers}
#'   \item{rank}{number of independent equations}
#' @section Errors:
#' `absp_no_integer_solution`: there are real solutions, but no integer one. `absp_incompatible`: the equations
#' contradict each other; the first error is a special case of this one. See [absp_errors].
#' @examples
#' r <- absp_isolve(rbind(c(6, 10)), 4)
#' r
#' # Other solutions
#' r$x + r$nullspace %*% rbind(-2:2)
#' @export
absp_isolve <- function(A, b, reduction = "each step") {
  unknowns <- colnames(A)
  A <- as_whole_matrix(A)
  b <- as_whole(b, "b")
  if (length(b) != nrow(A)) wrong("b must have %d elements, not %d", nrow(A), length(b))
  answer <- .Call(bind_isolve, A, b, as_reduction(reduction))
  # The library counts the rows from 0.
  answer$message <- sub("row [0-9]+ \\(counted from 0\\)", paste("row", answer$equation + 1L), answer$message)
  check_status(answer)
  x <- answer$x
  dim(x) <- NULL
  list(x = with_names(x, unknowns), nullspace = with_names(answer$nullspace, unknowns), rank = answer$rank)
}

#' Hermite normal form of an integer matrix
#'
#' Finds `L` and `U` with `A U = [L 0]`, where `U` is a square integer matrix with determinant 1 or -1.
#'
#' The first nonzero entry of each column of `L` is positive and larger than the entries on its left, which are not
#' negative. When the rows of `A` are independent `L` is lower triangular. `L` is unique, `U` is not. The entries of
#' `L` are often as large as a determinant, so for more than a dozen rows expect texts instead of numbers.
#'
#' @inheritParams absp_isolve
#' @inheritSection absp_isolve Large numbers
#' @return A list with elements
#'   \item{L}{the Hermite form, with `rank` columns}
#'   \item{U}{the transformation}
#'   \item{rank}{number of independent rows}
#'   \item{pivot_rows}{for each column of `L`, the row of its first nonzero entry}
#' @examples
#' A <- rbind(c(2, 4), c(1, 5))
#' h <- absp_hermite(A)
#' h$L
#' A %*% h$U
#' @export
absp_hermite <- function(A, reduction = "each step") {
  answer <- .Call(bind_hermite, as_whole_matrix(A), as_reduction(reduction))
  check_status(answer)
  list(L = answer$L, U = answer$U, rank = answer$rank, pivot_rows = answer$pivot_rows + 1L)
}

#' All the integer solutions of a system of inequalities
#'
#' Finds all the **integer** solutions of `A x <= b` when the rows of `A` are linearly independent, so at most as many as the
#' unknowns. There are then always infinitely many of them. Each one is written in exactly one way as
#' `points[, k] - steps %*% eta + nullspace %*% q`, where `eta >= 0` and `q` are vectors of integers.
#'
#' @inheritParams absp_isolve
#' @inheritSection absp_isolve Large numbers
#' @param A Matrix of whole numbers, with linearly independent rows.
#' @param max_points The number of columns of `points` can be as large as a determinant. If it is above `max_points` only one of
#'   them is computed, and `complete` is `FALSE`.
#' @return A list with elements
#'   \item{points}{the solutions with the smallest slacks, one per column}
#'   \item{steps}{a matrix with one column per inequality; `A %*% steps` is diagonal and positive}
#'   \item{nullspace}{basis of the integer null space, a matrix with `n - m` columns}
#'   \item{complete}{`FALSE` if `points` contains only one of its columns}
#' @section Errors:
#' `absp_dependent_rows`: the rows of `A` are linearly dependent, or more than its columns, and this method does not apply. See
#' [absp_errors].
#' @references
#' Esmaeili, H., Mahdavi-Amiri, N., Spedicato, E. (2001). ABS solution of a class of linear integer inequalities and integer
#' LP problems. *Optimization Methods and Software* 16, 179-192. \doi{10.1080/10556780108805835}
#' @seealso [absp_ilp()] for the best of these solutions.
#' @examples
#' # 2 x <= 3 and y <= 5
#' absp_iinequalities(rbind(c(2, 0), c(0, 1)), c(3, 5))
#' @export
absp_iinequalities <- function(A, b, max_points = 1000, reduction = "each step") {
  unknowns <- colnames(A)
  A <- as_whole_matrix(A)
  b <- as_whole(b, "b")
  if (length(b) != nrow(A)) wrong("b must have %d elements, not %d", nrow(A), length(b))
  answer <- .Call(bind_iinequalities, A, b, as_reduction(reduction), as_count(max_points, "max_points"))
  check_status(answer)
  list(
    points = with_names(answer$points, unknowns), steps = with_names(answer$steps, unknowns),
    nullspace = with_names(answer$nullspace, unknowns), complete = answer$complete
  )
}

#' Integer linear programming
#'
#' Minimises `c'x` subject to `A x <= b` with `x` integer, exactly, when the rows of `A` are linearly independent, so at most as
#' many inequalities as unknowns.
#'
#' The unknowns have no sign: write `x >= 0` among the inequalities, as `-x <= 0`. The rows of `A`, these included, must be
#' linearly independent.
#'
#' @inheritParams absp_iinequalities
#' @inheritSection absp_isolve Large numbers
#' @param c Vector of whole numbers, one per column of `A`.
#' @param max_steps Limits the work, measured in elementary steps. The default, `NULL`, always finds the optimum when
#'   `|det A|` is at most 2 millions (with fewer inequalities than unknowns: when the vectors `A x` are at least one integer
#'   vector out of 2 millions), and beyond that only on favourable problems.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{value}{`c'x`}
#'   \item{bound}{no integer solution has `c'x` below it: the minimum over the real numbers, rounded up}
#'   \item{ray}{`NULL`, except in the error described below}
#' @section Errors:
#' `absp_unbounded`: `c'x` decreases without limit. In the `result` of the error, `x + k * ray` satisfies the inequalities for every
#' whole `k >= 0`, and `sum(c * ray) < 0`; `bound` is `NULL`. `absp_not_converged`: `max_steps` reached; the `x` in the `result`
#' satisfies the inequalities, and no solution has `c'x` below `bound`. `absp_dependent_rows`: the rows of `A` are linearly
#' dependent, or more than its columns, and this method does not apply. See [absp_errors].
#' @examples
#' # Maximise 2 x + 3 y with 2 x + y <= 7 and x + 3 y <= 10
#' absp_ilp(cbind(x = c(2, 1), y = c(1, 3)), c(7, 10), c(-2, -3))
#' @export
absp_ilp <- function(A, b, c, max_steps = NULL) {
  unknowns <- colnames(A)
  A <- as_whole_matrix(A)
  b <- as_whole(b, "b")
  c <- as_whole(c, "c")
  if (length(b) != nrow(A)) wrong("b must have %d elements, not %d", nrow(A), length(b))
  if (length(c) != ncol(A)) wrong("c must have %d elements, not %d", ncol(A), length(c))
  answer <- .Call(bind_ilp, A, b, c, as_limit(max_steps, "max_steps"))
  if (is.null(answer$x)) check_status(answer) # always an error
  vector_of <- function(M) if (!is.null(M)) with_names(as.vector(M), unknowns)
  result <- list(
    x = vector_of(answer$x), value = as.vector(answer$value), bound = if (!is.null(answer$bound)) as.vector(answer$bound),
    ray = vector_of(answer$ray)
  )
  check_status(answer, result)
  result
}
