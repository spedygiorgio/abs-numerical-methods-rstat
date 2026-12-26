# Quadratic and linear programming, linear inequalities.

#' Quadratic programming with equality constraints
#'
#' Minimises `1/2 x'G x - g'x` subject to `C x = c`, by the ABS null-space method. Note the **minus** sign
#' before `g`.
#'
#' @param G Symmetric matrix, `n` x `n`. If it is indefinite on the null space of `C`, the result is a stationary
#'   point and not a minimum: this is *not* detected.
#' @param g Vector of `n` elements.
#' @param C,c The constraints: a matrix with `k` rows and `n` columns and a vector of `k` elements. Give both or
#'   neither. They may be redundant.
#' @param dep_tol,res_tol As in [absp_solve()], for the constraints.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{multipliers}{Lagrange multipliers, one per constraint: `G x + C' multipliers = g`; zero for a
#'     redundant constraint}
#'   \item{rank}{number of independent constraints}
#' @section Errors:
#' `absp_incompatible`: the constraints contradict each other. `absp_singular`: `G` is singular on the null space
#' of `C`. See [absp_errors].
#' @examples
#' # The point of the plane x + y + z = 3 nearest to (1, 2, 3)
#' absp_kkt(diag(3), c(1, 2, 3), C = rbind(c(1, 1, 1)), c = 3)
#' @export
absp_kkt <- function(G, g, C = NULL, c = NULL, dep_tol = NULL, res_tol = NULL) {
  unknowns <- colnames(G)
  G <- as_symmetric(G, "G")
  g <- as_real_vector(g, "g", nrow(G))
  equations <- as_constraints(C, c, nrow(G), base::c("C", "c"))
  answer <- .Call(
    bind_kkt, G, g, equations[[1]], equations[[2]], as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol")
  )
  check_status(answer) # no partial result: in case of error x is not meaningful
  list(x = with_names(answer$x, unknowns), multipliers = answer$multipliers, rank = answer$rank)
}

#' Quadratic programming with equations and inequalities
#'
#' Minimises `1/2 x'G x - g'x` subject to `A x = b` and `C x <= d`, with `G` positive definite. Note the
#' **minus** sign before `g`, as in [absp_kkt()].
#'
#' The method is the dual active-set one of Goldfarb and Idnani, whose steps are updates of Xia's form of the ABS
#' matrix. No feasible point is needed to start. With `G` the identity and `g = x0` the result is the point of
#' the feasible set nearest to `x0`. For many programs that differ only in `g`, `b` and `d`, [absp_qp_sequence()] is
#' faster.
#'
#' @param G Symmetric positive definite matrix, `n` x `n`.
#' @param g Vector of `n` elements.
#' @param A,b The equations: a matrix with `n` columns and a vector. Give both or neither. Redundant rows are
#'   accepted.
#' @param C,d The inequalities `C x <= d`, in the same form. Write `a'x >= beta` as `-a'x <= -beta`.
#' @param tol Violation accepted, for rows scaled to norm 1, relative to `|right-hand side| + max|x|`.
#' @param dep_tol As in [absp_solve()], for the constraints. The default, `NULL`, is `1e-10`.
#' @param max_iter Largest number of steps. The default, `NULL`, is `50 + 20 (m + k + n)`, with `m` equations and
#'   `k` inequalities.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{y}{multipliers of the equations}
#'   \item{z}{multipliers of the inequalities: never negative, zero where `C x < d`}
#'   \item{iterations}{steps of the method}
#'
#'   The multipliers satisfy `G x + A'y + C'z = g`.
#' @section Errors:
#' `absp_incompatible`: no point satisfies the constraints; [absp_feasible()] gives a proof.
#' `absp_not_positive_definite`: `G` is not positive definite. `absp_not_converged`: `max_iter` was reached; the
#' `result` of the error is the last point, which violates some constraints. See [absp_errors].
#' @examples
#' # The point nearest to (2, 1) with x + y <= 1
#' absp_qp(diag(2), c(2, 1), C = rbind(c(1, 1)), d = 1)$x
#' @export
absp_qp <- function(G, g, A = NULL, b = NULL, C = NULL, d = NULL, tol = 1e-10, dep_tol = NULL, max_iter = NULL) {
  unknowns <- colnames(G)
  G <- as_symmetric(G, "G")
  g <- as_real_vector(g, "g", nrow(G))
  equations <- as_constraints(A, b, nrow(G), c("A", "b"))
  inequalities <- as_constraints(C, d, nrow(G), c("C", "d"))
  answer <- .Call(
    bind_qp, G, g, equations[[1]], equations[[2]], inequalities[[1]], inequalities[[2]],
    as_positive(tol), as_tolerance(dep_tol, "dep_tol"), as_limit(max_iter)
  )
  result <- list(x = with_names(answer$x, unknowns), y = answer$y, z = answer$z, iterations = answer$iterations)
  check_status(answer, if (answer$status == 3L) result) # x means something only if the limit was reached
  result
}

#' Quadratic programs in sequence
#'
#' Quadratic programs with the same matrices `G`, `A` and `C`, while the vectors `g`, `b` and `d` change: minimise
#' `1/2 x'G x - g'x` subject to `A x = b` and `C x <= d`. Each program starts from the constraints active at the
#' solution before, which saves most of the work when the programs are similar, as in predictive control and in
#' parametric studies. The answers are those of [absp_qp()], up to rounding.
#'
#' @inheritParams absp_qp
#' @param A Matrix of the equations, with `n` columns, or `NULL` if there are none.
#' @param C Matrix of the inequalities `C x <= d`, in the same form.
#' @param max_iter Largest number of steps for one program, as in [absp_qp()].
#' @return An object `q` of class `absp_qp_sequence`.
#'   \item{`q$solve(g, b, d)`}{solves the program with these vectors. `b` and `d` are required if there are equations
#'     and inequalities respectively. Value and errors are those of [absp_qp()]; `iterations` counts also the
#'     constraints of the program before that are no longer active. After an error the sequence can still be used.}
#'   \item{`q$n`, `q$m`, `q$k`}{number of unknowns, equations and inequalities}
#'
#'   The object is changed in place, like that of [absp_stream()]. It cannot be saved with [saveRDS()] nor sent to
#'   another process.
#' @section Errors:
#' `absp_not_positive_definite`: `G` is not positive definite. See [absp_errors].
#' @examples
#' # The points of the half-plane x + y <= 1 nearest to (2, 1) and to (2, 2)
#' q <- absp_qp_sequence(diag(2), C = rbind(c(1, 1)))
#' q$solve(c(2, 1), d = 1)$x
#' q$solve(c(2, 2), d = 1)$x
#' @export
absp_qp_sequence <- function(G, A = NULL, C = NULL, tol = 1e-10, dep_tol = NULL, max_iter = NULL) {
  unknowns <- colnames(G)
  G <- as_symmetric(G, "G")
  n <- nrow(G)
  A <- if (is.null(A)) matrix(0, 0, n) else as_real_matrix(A, "A", columns = n)
  C <- if (is.null(C)) matrix(0, 0, n) else as_real_matrix(C, "C", columns = n)
  created <- .Call(
    bind_qp_create, G, A, C, as_positive(tol), as_tolerance(dep_tol, "dep_tol"), as_limit(max_iter)
  )
  check_status(created)
  pointer <- created$pointer # R releases the memory when the sequence is no longer used
  m <- nrow(A)
  k <- nrow(C)

  # Right-hand side of the constraints; it may be left out if there are none.
  side <- function(v, name, size, rows_of) {
    if (is.null(v) && size > 0L) wrong("%s is required, because the sequence has a matrix %s", name, rows_of)
    as_real_vector(if (is.null(v)) numeric() else v, name, size)
  }

  # The object is an environment that contains the function, as in absp_stream().
  sequence <- new.env(parent = emptyenv())
  sequence$n <- n
  sequence$m <- m
  sequence$k <- k
  sequence$solve <- function(g, b = NULL, d = NULL) {
    answer <- .Call(
      bind_qp_next, pointer, as_real_vector(g, "g", n), side(b, "b", m, "A"), side(d, "d", k, "C")
    )
    result <- list(x = with_names(answer$x, unknowns), y = answer$y, z = answer$z, iterations = answer$iterations)
    check_status(answer, if (answer$status == 3L) result) # x means something only if the limit was reached
    result
  }
  lockEnvironment(sequence, bindings = TRUE)
  structure(sequence, class = "absp_qp_sequence")
}

#' @export
print.absp_qp_sequence <- function(x, ...) {
  cat(sprintf("<absp_qp_sequence, %d unknowns, %d equations, %d inequalities>\n", x$n, x$m, x$k))
  invisible(x)
}

#' A point that satisfies equations and inequalities, or a proof that none exists
#'
#' Finds `x` with `A x = b` and `C x <= d`. Give at least one of the two pairs. Any shape and rank are accepted.
#'
#' @inheritParams absp_qp
#' @param A,b The equations: a matrix and a vector. Give both or neither.
#' @param max_iter Largest number of steps. The default, `NULL`, is `200 + 20 (k + n)`, with `k` inequalities in
#'   `n` unknowns.
#' @return The vector `x`.
#' @section Errors:
#' `absp_incompatible`: there is no such point. The `result` of the error is the proof (Farkas): a list of two
#' vectors with `A'y + C'z = 0`, `z >= 0` and `b'y + d'z = -1`. A solution `x` would give
#' `0 = (A'y + C'z)'x <= b'y + d'z = -1`, which is impossible.
#'
#' `absp_not_converged`: undecided, because of `max_iter` or of rounding errors. `result` is the last point.
#' See [absp_errors].
#' @examples
#' C <- rbind(1, -1)
#' absp_feasible(C = C, d = c(3, -3)) # x <= 3 and x >= 3
#'
#' # x <= 1 and x >= 3: half of the first plus half of the second gives 0 <= -1
#' tryCatch(absp_feasible(C = C, d = c(1, -3)), absp_incompatible = function(e) e$result$z)
#' @export
absp_feasible <- function(A = NULL, b = NULL, C = NULL, d = NULL, tol = 1e-10, dep_tol = NULL, max_iter = NULL) {
  if (is.null(A) && is.null(C)) wrong("give A and b, or C and d, or all of them")
  unknowns <- colnames(A)
  if (is.null(unknowns)) unknowns <- colnames(C)
  n <- if (is.null(A)) ncol(as_real_matrix(C, "C")) else ncol(as_real_matrix(A, "A"))
  equations <- as_constraints(A, b, n, c("A", "b"))
  inequalities <- as_constraints(C, d, n, c("C", "d"))
  answer <- .Call(
    bind_feasible, equations[[1]], equations[[2]], inequalities[[1]], inequalities[[2]],
    as_positive(tol), as_tolerance(dep_tol, "dep_tol"), as_limit(max_iter)
  )
  x <- with_names(answer$x, unknowns)
  check_status(answer, if (answer$status == 1L) answer[c("y", "z")] else x)
  x
}

#' Linear programming
#'
#' Minimises `c'x` subject to `A x = b` and `0 <= x <= upper`, by a primal-dual interior point method that uses
#' Huang's factors. An inequality `a'x <= beta` becomes an equation by adding an unknown: `a'x + s = beta`,
#' `s >= 0`.
#'
#' @param A Matrix with `m` rows and `n` columns, at least one of each.
#' @param b Vector of `m` elements.
#' @param c Vector of `n` elements, the costs.
#' @param upper Upper bounds, positive: a number, or a vector of `n` elements with `Inf` where there is none.
#'   `NULL` means no upper bounds.
#' @param tol Relative infeasibility and duality gap at which the iteration stops.
#' @param max_iter Largest number of iterations.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{y}{multipliers of the equations (dual variables)}
#'   \item{objective}{value of `c'x`}
#'   \item{iterations}{iterations of the method}
#' @section Errors:
#' `absp_incompatible`: no `x` satisfies the constraints. The element `y` of the `result` of the error proves it. Let
#' `g = A'y`, and let `s` be the sum of `upper_j max(g_j, 0)` over the finite upper bounds: `g_j <= 0` where there is no
#' upper bound, and `b'y - s = 1`, while a solution would give `b'y = g'x <= s`.
#'
#' `absp_unbounded`: the constraints have solutions, but `c'x` decreases without limit. The `x` of the `result` is **not** a
#' solution: it is the direction that proves it, with `A x = 0`, `x >= 0`, `c'x = -1` and `x_j = 0` where `upper_j` is
#' finite.
#'
#' `absp_not_converged`: the `result` is the best point found. See [absp_errors].
#' @examples
#' # Maximise 3 x + 5 y with x <= 4, 2 y <= 12, 3 x + 2 y <= 18, x and y >= 0
#' A <- cbind(rbind(c(1, 0), c(0, 2), c(3, 2)), diag(3))
#' r <- absp_lp(A, b = c(4, 12, 18), c = c(-3, -5, 0, 0, 0))
#' r$x[1:2]
#' -r$objective
#'
#' # Maximise x with x = y: no limit, in the direction (1, 1)
#' tryCatch(absp_lp(rbind(c(1, -1)), 0, c(-1, 0)), absp_unbounded = function(e) e$result$x)
#' @export
absp_lp <- function(A, b, c, upper = NULL, tol = 1e-8, max_iter = 100) {
  unknowns <- colnames(A)
  A <- as_real_matrix(A, "A")
  n <- ncol(A)
  if (nrow(A) == 0L || n == 0L) wrong("A must have at least one row and one column")
  b <- as_real_vector(b, "b", nrow(A))
  c <- as_real_vector(c, "c", n)
  if (!is.null(upper)) { # not through as_real_vector(), which refuses infinity
    if (!is.numeric(upper) || !length(upper) %in% base::c(1L, n)) {
      wrong("upper must be a number or have %d elements", n)
    }
    upper <- rep_len(as.double(upper), n)
    if (anyNA(upper) || any(upper <= 0)) wrong("the upper bounds must be positive")
  }
  answer <- .Call(bind_lp, A, b, c, upper, as_positive(tol), as_count(max_iter, "max_iter"))
  result <- list(
    x = with_names(answer$x, unknowns), y = answer$y, objective = answer$objective, iterations = answer$iterations
  )
  check_status(answer, result)
  result
}
