# Band matrices, also with some full rows and columns at the end.

# A number of diagonals, rows or columns: 0 is allowed.
as_size <- function(x, name) {
  if (!is_number(x) || x < 0 || x != round(x) || x > .Machine$integer.max) wrong("%s must be a whole number, 0 or more", name)
  as.integer(x)
}

#' Band matrices, also with full rows and columns at the end
#'
#' Solves `A x = b`, for a matrix of any shape and rank of the form
#' ```
#' A = [ B  E ]     B  band matrix: kl diagonals below the main one, ku above
#'     [  C   ]     E  the last p columns, C the last q rows, both full
#' ```
#' `B` may be singular. Periodic problems have this form, with `p = q = 1`. `absp_banded_rows()` computes the rows one at
#' a time with a function, and never stores them.
#'
#' The method is the implicit LX algorithm with a moving window: about `n (kl + p + q) (ku + p)` operations.
#'
#' `absp_banded_rows()` is meant for a matrix full below the diagonal with few diagonals above it, `kl = length(b)`: for example
#' an equation with an integral over the past. Such a matrix has `n^2 / 2` elements, but the memory needed is only
#' about `2 n (ku + 1)` numbers. As each row is seen only once, the solution is not checked at the end.
#'
#' @param kl,ku Number of diagonals below and above the main one. In `absp_banded_rows()` they can be larger than the matrix.
#' @param AB Matrix with `kl + ku + 1` rows and `n - p` columns: the diagonals of `B`, one per row, the upper ones first, as in LAPACK:
#'   `AB[ku + 1 + i - j, j]` is `B[i, j]`. The places outside the matrix must contain finite numbers, which are not used.
#' @param b Vector of `m` elements.
#' @param last_cols Matrix `E`, with `m - q` rows and `p` columns; `NULL` if there is none.
#' @param last_rows Matrix `C`, with `q` rows and `n` columns; `NULL` if there is none.
#' @param dep_tol,res_tol As in [absp_solve()], but the default of `dep_tol` is `1e-10`.
#' @param row Function: `row(i)` returns the elements of row `i` from column 1 on. They can be fewer than `n`: the others are
#'   zero. Elements outside the band and the border are ignored. Each row is asked for once, the full ones first.
#' @param n Number of unknowns; the default is the length of `b`.
#' @param border_rows,border_cols How many rows and columns at the end are full.
#' @return A list with elements
#'   \item{x}{a basic solution}
#'   \item{rank}{numerical rank of `A`; the solution is unique only if it equals `n`}
#' @section Errors:
#' `absp_incompatible`: the equations contradict each other. `absp_not_converged`: rounding errors were too large, or a number
#' overflowed, or a row contains `NA`. See [absp_errors]. An error raised by `row` reaches the caller unchanged.
#' @seealso [absp_sparse_lstsq()] for least squares with a band matrix.
#' @examples
#' # A periodic problem: 3 x[i] - x[i-1] - x[i+1] = 1, with i modulo 5
#' AB <- rbind(rep(-1, 4), 3, -1)
#' absp_banded_solve(1, 1, AB, rep(1, 5), last_cols = c(-1, 0, 0, -1), last_rows = rbind(c(-1, 0, 0, -1, 3)))
#'
#' # Row i is 1, 1, ..., 1 (i times): x is the difference of b
#' absp_banded_rows(function(i) rep(1, i), b = c(1, 3, 6, 10), kl = 4, ku = 0)$x
#' @export
absp_banded_solve <- function(kl, ku, AB, b, last_cols = NULL, last_rows = NULL, dep_tol = NULL, res_tol = NULL) {
  kl <- as_size(kl, "kl")
  ku <- as_size(ku, "ku")
  AB <- as_real_matrix(AB, "AB", rows = kl + ku + 1)
  b <- as_real_vector(b, "b", length(b))
  # A vector is one column of E.
  if (!is.null(last_cols) && is.null(dim(last_cols))) last_cols <- matrix(last_cols)
  if (is.null(last_rows)) q <- 0L else q <- nrow(last_rows <- as_real_matrix(last_rows, "last_rows"))
  if (q > length(b)) wrong("last_rows has %d rows, more than the %d elements of b", q, length(b))
  last_cols <- if (is.null(last_cols)) matrix(0, length(b) - q, 0) else as_real_matrix(last_cols, "last_cols", rows = length(b) - q)
  n <- ncol(AB) + ncol(last_cols)
  last_rows <- if (is.null(last_rows)) matrix(0, 0, n) else as_real_matrix(last_rows, "last_rows", columns = n)
  answer <- .Call(
    bind_banded_solve, kl, ku, AB, last_cols, last_rows, b, as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol")
  )
  result <- list(x = answer$x, rank = answer$rank)
  check_status(answer, if (answer$status != 1L) result) # incompatible: x is not meaningful
  result
}

#' @rdname absp_banded_solve
#' @export
absp_banded_rows <- function(row, b, kl, ku, n = length(b), border_rows = 0, border_cols = 0, dep_tol = NULL, res_tol = NULL) {
  as_function(row, "row")
  b <- as_real_vector(b, "b", length(b))
  n <- as_size(n, "n")
  border_rows <- as_size(border_rows, "border_rows")
  border_cols <- as_size(border_cols, "border_cols")
  if (border_rows > length(b) || border_cols > n) wrong("the border is larger than the matrix")
  values <- function(unused, i) {
    a <- row(i)
    if (length(a) > n) wrong("row must return at most %d numbers, not %d", n, length(a))
    c(as_values(a, "row", length(a)), numeric(n - length(a)))
  }
  answer <- .Call(
    bind_banded_rows, values, b, n, as_size(kl, "kl"), as_size(ku, "ku"), border_rows, border_cols,
    as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol")
  )
  check_status(answer, NULL)
  list(x = answer$x, rank = answer$rank)
}
