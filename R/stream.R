stream_kinds <- c("basic", "minnorm", "editable") # ABSP_STREAM_BASIC, _MINNORM, _EDITABLE, in this order

#' Equations that arrive one at a time
#'
#' A linear system in `n` unknowns to which equations are added one at a time. After each equation the solution is
#' up to date, at a cost of the order of `n * rank` or `n * n` operations instead of those of a new solution from
#' scratch. Before the first equation the solution is zero.
#'
#' @param n Number of unknowns.
#' @param kind The solution to keep when there are many: `"basic"`, as [absp_solve()], or `"minnorm"`, the one of
#'   minimum norm, as [absp_minnorm()]. `"editable"` keeps a basic one and also allows the equations to be removed and
#'   changed, with three times the memory of `"basic"`.
#' @param dep_tol,res_tol As in [absp_solve()], but the default `dep_tol` is `1e-10`.
#'
#' @return An object `s` of class `absp_stream`, used as follows.
#'   \item{`s$add(a, beta)`}{adds the equation `a'x = beta`. `TRUE` if it is new, `FALSE` if the previous ones already
#'     imply it. If it contradicts them, the error is `absp_incompatible` (see [absp_errors]): the equation is ignored
#'     and the stream can still be used.}
#'   \item{`s$x`}{the current solution}
#'   \item{`s$rank`}{number of independent equations so far}
#'   \item{`s$nullspace()`}{basis of their null space, as in [absp_nullspace()]}
#'   \item{`s$n`, `s$kind`}{the arguments}
#'
#'   With `kind = "editable"` also:
#'   \item{`s$remove(i)`}{removes equation `i`}
#'   \item{`s$rank_one(u, v)`}{changes the matrix of the equations from `A` to `A + u v'`, with the same right-hand
#'     sides. `u` has one element per equation held, `v` one per unknown. The value is `NULL`, or the number of an
#'     equation that has become a combination of the others and was therefore removed. If the new equations would
#'     contradict each other the error is `absp_incompatible` and nothing changes.}
#'   \item{`s$set_rhs(b)`}{replaces the right-hand sides, one per equation held}
#'
#' @section Equations held by an editable stream:
#' The stream holds only the equations for which `s$add()` returned `TRUE`, numbered from 1 in the order in which they
#' arrived. After a removal those that follow move back by one place. The redundant ones were never held: if some of
#' them become independent because of the removal, add them again.
#'
#' To replace row `i`: `u` is zero except `u[i] = 1`, and `v = new - old`. To replace column `j`: `u = new - old`, and
#' `v` is zero except `v[j] = 1`.
#'
#' @section One object, not a copy:
#' Unlike most objects of R, a stream is changed in place: after `t <- s`, the names `t` and `s` are the same stream.
#' It cannot be saved with [saveRDS()] nor sent to another process.
#'
#' @examples
#' s <- absp_stream(2, "minnorm")
#' s$add(c(1, 1), 2)
#' s$x
#' s$add(c(2, 2), 4) # nothing new
#'
#' s <- absp_stream(2, "editable")
#' s$add(c(1, 0), 1)
#' s$add(c(0, 1), 2)
#' s$x
#' s$rank_one(c(0, 1), c(1, 0)) # the second equation becomes x + y = 2
#' s$x
#' s$remove(1)
#' s
#' @export
absp_stream <- function(n, kind = "basic", dep_tol = NULL, res_tol = NULL) {
  n <- as_count(n, "n")
  code <- if (is.character(kind) && length(kind) == 1L) match(kind, stream_kinds) else NA
  if (is.na(code)) wrong("kind must be \"basic\", \"minnorm\" or \"editable\"")
  created <- .Call(
    bind_stream_create, code - 1L, n, as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol")
  )
  check_status(created)
  pointer <- created$pointer # R releases the memory when the stream is no longer used

  solution <- function() {
    answer <- .Call(bind_stream_solution, pointer, n)
    check_status(answer)
    answer
  }
  need_editable <- function() {
    if (kind != "editable") {
      wrong("a stream of kind \"%s\" cannot be changed: create it with kind = \"editable\"", kind)
    }
  }

  # The object is an environment that contains the functions; x and rank are computed when they are read.
  stream <- new.env(parent = emptyenv())
  stream$n <- n
  stream$kind <- kind
  makeActiveBinding("x", function(value) {
    if (!missing(value)) wrong("the solution of a stream cannot be assigned")
    solution()$x
  }, stream)
  makeActiveBinding("rank", function(value) {
    if (!missing(value)) wrong("the rank of a stream cannot be assigned")
    solution()$rank
  }, stream)

  stream$add <- function(a, beta) {
    a <- as_real_vector(a, "a", n)
    beta <- as_real_vector(beta, "beta", 1L)
    answer <- .Call(bind_stream_add, pointer, a, beta)
    check_status(answer)
    answer$added
  }
  stream$nullspace <- function() {
    rank <- solution()$rank
    answer <- .Call(bind_stream_nullspace, pointer, n)
    check_status(answer)
    answer$Z[, seq_len(n - rank), drop = FALSE]
  }
  stream$remove <- function(i) {
    need_editable()
    i <- as_count(i, "i")
    held <- solution()$rank
    if (i > held) wrong("there is no equation %d: the stream holds %d", i, held)
    check_status(.Call(bind_stream_remove, pointer, i - 1L))
    invisible(NULL)
  }
  stream$rank_one <- function(u, v) {
    need_editable()
    u <- as_real_vector(u, "u", solution()$rank)
    v <- as_real_vector(v, "v", n)
    answer <- .Call(bind_stream_rank_one, pointer, u, v)
    check_status(answer)
    if (answer$removed < 0L) invisible(NULL) else answer$removed + 1L
  }
  stream$set_rhs <- function(b) {
    need_editable()
    check_status(.Call(bind_stream_set_rhs, pointer, as_real_vector(b, "b", solution()$rank)))
    invisible(NULL)
  }

  lockEnvironment(stream, bindings = TRUE)
  structure(stream, class = "absp_stream")
}

#' @export
print.absp_stream <- function(x, ...) {
  cat(sprintf("<absp_stream %s, %d independent equations in %d unknowns>\n", x$kind, x$rank, x$n))
  invisible(x)
}
