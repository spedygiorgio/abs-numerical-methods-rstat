#' Linear systems with a random right-hand side
#'
#' Solves `A x = b` when `b` is random: mean and covariance of the solution.
#'
#' The solution is `x1 - G (A x1 - b)`, where `x1` is a starting point independent of `b`. It is normal if `b` and
#' `x1` are. Without `x_mean` and `x_cov`, `x1 = 0`. When there are many solutions, the one of smallest total
#' variance is chosen (Huang's method, `G` is the pseudoinverse of `A`).
#'
#' @param A Matrix with `m` rows and `n` columns, not random.
#' @param b Mean of the right-hand side, a vector of `m` elements.
#' @param b_cov Its covariance matrix. With `NULL`, `b` is constant.
#' @param x_mean,x_cov Mean and covariance of the starting point `x1`; `NULL` means zero.
#' @param conditional If `TRUE`, `x_mean` and `x_cov` describe what is known of `x` beforehand, a normal law, and
#'   the result is that law **conditioned** on `A x = b` (weighted Huang method). `x_cov` is then required.
#' @param dep_tol,res_tol As in [absp_solve()], but the default `dep_tol` is `1e-10`.
#' @param sd_tol A redundant equation is compatible only if its violation is zero with probability 1: its
#'   standard deviation must be below `sd_tol` times the size of the terms. The default, `NULL`, is `1e-6`.
#' @return A list with elements
#'   \item{x}{mean of the solution}
#'   \item{cov}{covariance matrix of the solution}
#'   \item{G}{matrix with which every outcome of `b` and `x1` gives a solution, `x1 - G (A x1 - b)`}
#'   \item{rank}{numerical rank of `A`}
#' @section Errors:
#' `absp_incompatible`: there is no solution, for example when two equal rows of `A` have independent right-hand
#' sides. `absp_not_positive_definite`: `conditional` is `TRUE` and `x_cov` is not positive semidefinite (only
#' partly detected). `absp_not_converged`: numbers at the limits of double precision spoiled a step, and there
#' is no answer. See [absp_errors].
#' @examples
#' # x + y = b, where b has mean 2 and variance 4
#' absp_stochastic(rbind(c(1, 1)), 2, matrix(4))
#' @export
absp_stochastic <- function(A, b, b_cov = NULL, x_mean = NULL, x_cov = NULL, conditional = FALSE,
                            dep_tol = NULL, res_tol = NULL, sd_tol = NULL) {
  unknowns <- colnames(A)
  A <- as_real_matrix(A, "A")
  b <- as_real_vector(b, "b", nrow(A))
  if (!is.null(b_cov)) b_cov <- as_symmetric(b_cov, "b_cov", nrow(A))
  if (!is.null(x_mean)) x_mean <- as_real_vector(x_mean, "x_mean", ncol(A))
  if (!is.null(x_cov)) x_cov <- as_symmetric(x_cov, "x_cov", ncol(A))
  if (!isTRUE(conditional) && !isFALSE(conditional)) wrong("conditional must be TRUE or FALSE")
  if (conditional && is.null(x_cov)) wrong("x_cov is required with conditional = TRUE")
  answer <- .Call(
    bind_stochastic, conditional, A, b, b_cov, x_mean, x_cov,
    as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol"), as_tolerance(sd_tol, "sd_tol")
  )
  check_status(answer) # no partial result
  cov <- with_names(answer$cov, unknowns)
  if (!is.null(unknowns)) colnames(cov) <- unknowns
  list(x = with_names(answer$x, unknowns), cov = cov, G = with_names(answer$G, unknowns), rank = answer$rank)
}
