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
