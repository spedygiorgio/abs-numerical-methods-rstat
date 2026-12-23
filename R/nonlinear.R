# Nonlinear equations and nonlinear least squares.  The C code calls the functions `value`, `derivative` and
# `residual` defined here, which check what the functions of the user return.

as_function <- function(x, name) if (is.function(x)) x else wrong("%s must be a function", name)

# Starting point, with its names set apart: they are given back to the functions of the user and to the solution.
as_start <- function(x0) {
  if (length(x0) == 0L) wrong("x0 is empty")
  list(x = as_real_vector(x0, "x0", length(x0)), names = names(x0))
}

#' Systems of nonlinear equations
#'
#' Solves `f(x) = 0`, `n` equations in `n` unknowns, with the nonlinear ABS methods. They treat one equation at a time,
#' each at the point that already satisfies the previous ones.
#'
#' The methods `"implicit_lu"` and `"huang"` evaluate the equations at different points. If each equation can be
#' computed alone, `componentwise = TRUE` saves most of the work. If it cannot and there is no `jacobian`, `"newton"`
#' needs fewer calls of `f`.
#'
#' If `f` is not defined at a point it may return `NaN`: with `safeguards` the step is then shortened.
#'
#' @param f Function: `f(x)` returns the `n` values. With `componentwise = TRUE`, `f(i, x)` returns the value of
#'   equation `i` alone, counted from 1.
#' @param x0 Starting point, a vector of `n` elements. Its names, if any, are also given to the `x` that `f`
#'   receives. If the method fails, another starting point may work.
#' @param jacobian Function: `jacobian(x)` returns the `n` x `n` matrix of the derivatives, one row per equation. With
#'   `componentwise = TRUE`, `jacobian(i, x)` returns row `i`. When it is `NULL`, derivatives are replaced by differences.
#' @param method `"implicit_lu"` is Brown's method, `"huang"` Brent's one; `"newton"` is there for comparison.
#'   `"quasi_newton"` computes the derivatives once and then corrects them: the cheapest iterations, but it fails more
#'   often from a poor starting point.
#' @param componentwise See `f`.
#' @param safeguards Orders the equations by nonlinearity and shortens the steps so that `f` decreases. Without them the
#'   methods are those published, unpredictable far from a solution.
#' @param tol Largest `|f_i(x)|` accepted. It is an absolute value: write the equations in sensible units.
#' @param max_iter Largest number of iterations.
#' @return A list with elements
#'   \item{x}{the solution}
#'   \item{residual}{largest `|f_i(x)|`}
#'   \item{iterations}{iterations performed}
#'   \item{evaluations}{calls of `f`}
#' @section Errors:
#' `absp_not_converged`: the `result` of the error is the best point found, and the message says why the method
#' stopped. See [absp_errors]. An error raised by `f` or `jacobian` reaches the caller unchanged.
#' @examples
#' # A circle and a hyperbola
#' f <- function(x) c(x[1]^2 + x[2]^2 - 5, x[1] * x[2] - 2)
#' absp_nonlinear(f, c(3, 0.5))
#' @export
absp_nonlinear <- function(f, x0, jacobian = NULL, method = "implicit_lu", componentwise = FALSE, safeguards = TRUE,
                           tol = 1e-10, max_iter = 100) {
  as_function(f, "f")
  start <- as_start(x0)
  n <- length(start$x)
  as_flag(componentwise, "componentwise")
  value <- function(x, i) {
    names(x) <- start$names
    if (componentwise) as_values(f(i, x), "f", 1L) else as_values(f(x), "f", n)
  }
  derivative <- if (!is.null(jacobian)) {
    as_function(jacobian, "jacobian")
    function(x, i) {
      names(x) <- start$names
      if (componentwise) as_values(jacobian(i, x), "jacobian", n) else as_derivatives(jacobian(x), "jacobian", n, n)
    }
  }
  answer <- .Call(
    bind_nonlinear, as_choice(method, c("implicit_lu", "huang", "newton", "quasi_newton"), "method"), !componentwise,
    value, derivative, start$x, as_flag(safeguards, "safeguards"), as_positive(tol), as_count(max_iter, "max_iter")
  )
  result <- list(
    x = with_names(answer$x, start$names), residual = answer$residual, iterations = answer$iterations,
    evaluations = answer$evaluations
  )
  check_status(answer, result)
  result
}

#' Nonlinear least squares
#'
#' Minimises the sum of the squares of `f(x)`, `m` functions of `n` unknowns, with the orthogonally scaled ABS methods
#' and Levenberg-Marquardt damping. The point found is stationary, usually a *local* minimum.
#'
#' Unlike [stats::nls()], it takes a function and not a formula, and the residuals may be zero.
#'
#' @param f Function: `f(x)` returns the `m` values, for example the differences between a model and the data.
#' @param x0 Starting point, a vector of `n` elements. Its names, if any, are also given to the `x` that `f`
#'   receives.
#' @param jacobian Function: `jacobian(x)` returns the `m` x `n` matrix of the derivatives.
#' @param jvp Function: `jvp(x, d)` returns the product of that matrix and the vector `d`, without computing the matrix.
#'   Give at most one of `jacobian` and `jvp`; with neither, derivatives are replaced by differences.
#' @param method `"predicted"` takes each column of the derivatives at the point already improved by the previous
#'   ones, and `"refreshed"` adds an evaluation per column, for problems with large residuals. Both therefore call
#'   `jacobian` `n` times or more per iteration, while `"gauss_newton"` (Levenberg-Marquardt) calls it once: if the whole
#'   matrix is expensive, use `jvp` or `"gauss_newton"`.
#' @param tol The point is stationary when the cosine of the angle between `f` and each direction tried is below
#'   `tol`. The iteration also ends when the sum cannot decrease any more in double precision.
#' @param max_iter Largest number of iterations.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{sum_squares}{sum of the squares of `f(x)`}
#'   \item{iterations}{iterations performed}
#'   \item{evaluations}{calls of `f`}
#' @section Errors:
#' `absp_not_converged`: the `result` of the error is the best point found. See [absp_errors]. An error raised by the
#' functions given reaches the caller unchanged.
#' @examples
#' # Speed of an enzymatic reaction: the Michaelis-Menten law
#' treated <- subset(Puromycin, state == "treated")
#' f <- function(p) with(treated, p[["Vm"]] * conc / (p[["K"]] + conc) - rate)
#' absp_nonlinear_lstsq(f, c(Vm = 200, K = 0.05))
#' @export
absp_nonlinear_lstsq <- function(f, x0, jacobian = NULL, jvp = NULL, method = "predicted", tol = 1e-10, max_iter = 200) {
  as_function(f, "f")
  if (!is.null(jacobian) && !is.null(jvp)) wrong("give jacobian or jvp, not both")
  if (!is.null(jacobian)) as_function(jacobian, "jacobian")
  if (!is.null(jvp)) as_function(jvp, "jvp")
  start <- as_start(x0)
  n <- length(start$x)
  named <- function(x) {
    names(x) <- start$names
    x
  }
  first <- f(named(start$x)) # only to know m; the value is used for the first evaluation
  m <- length(first)
  if (m == 0L) wrong("f must return a vector, not empty")
  latest <- NULL # the latest point where the matrix of the derivatives was computed, and the matrix
  J <- NULL
  residual <- function(x, d) {
    if (is.null(d)) { # the values are wanted
      values <- if (is.null(first)) f(named(x)) else first
      first <<- NULL
      return(as_values(values, "f", m))
    }
    if (!is.null(jvp)) return(as_values(jvp(named(x), d), "jvp", m))
    if (!identical(x, latest)) {
      J <<- matrix(as_derivatives(jacobian(named(x)), "jacobian", m, n), m, n)
      latest <<- x
    }
    as.double(J %*% d)
  }
  answer <- .Call(
    bind_nonlinear_lstsq, as_choice(method, c("predicted", "refreshed", "gauss_newton"), "method"), m, residual,
    !is.null(jacobian) || !is.null(jvp), start$x, as_positive(tol), as_count(max_iter, "max_iter")
  )
  result <- list(
    x = with_names(answer$x, start$names), sum_squares = answer$sum_squares, iterations = answer$iterations,
    evaluations = answer$evaluations
  )
  check_status(answer, result)
  result
}
