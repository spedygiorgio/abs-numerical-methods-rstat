# Nonlinear equations, nonlinear least squares, minimum of a function under linear constraints.  The C code calls the
# functions `value`, `derivative`, `residual` and `slope` defined here, which check what the functions of the user return.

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
#'   often from a poor starting point. With `componentwise = FALSE` it takes all the equations at the same point
#'   (Broyden's method).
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
#'   ones, and `"refreshed"` adds an evaluation per column, for problems with large residuals. `"columns"` is as
#'   `"predicted"`, but it computes `f` too at each of those points (Spedicato and Huang 1992). These three therefore call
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
    bind_nonlinear_lstsq, as_choice(method, c("predicted", "refreshed", "gauss_newton", "columns"), "method"), m,
    residual,
    !is.null(jacobian) || !is.null(jvp), start$x, as_positive(tol), as_count(max_iter, "max_iter")
  )
  result <- list(
    x = with_names(answer$x, start$names), sum_squares = answer$sum_squares, iterations = answer$iterations,
    evaluations = answer$evaluations
  )
  check_status(answer, result)
  result
}

#' Minimum of a smooth function under linear constraints
#'
#' Minimises `f(x)`, a smooth function of `n` unknowns, subject to `A x = b` and `C x <= d`, by an active-set method. The
#' directions are given by Xia's form of the ABS matrix, with quasi-Newton (BFGS) updates. The point found is stationary,
#' usually a *local* minimum. For a quadratic `f` use [absp_qp()].
#'
#' Unlike [stats::constrOptim()], it accepts equations and a starting point that does not satisfy the constraints.
#'
#' If `f` is not defined at a point it may return `NaN`: the step is then shortened, and `gradient` is not called there.
#'
#' @inheritParams absp_qp
#' @param f Function: `f(x)` returns a number.
#' @param x0 Starting point, a vector of `n` elements. Its names, if any, are also given to the `x` that `f` receives. If it
#'   does not satisfy the constraints, the nearest point that does is used.
#' @param gradient Function: `gradient(x)` returns the `n` derivatives. When it is `NULL` they are replaced by differences,
#'   `2 n + 1` calls of `f` per point, which leave the constraints by up to `1e-5` of the largest `|x_j|`. Otherwise `f` is
#'   called only at points that satisfy the constraints, apart from rounding errors.
#' @param tol The point is stationary when the largest element of `gradient(x) + A'y + C'z` is below `tol` times that of
#'   the gradient, or when the decrease of `f` still expected is below `tol^2 |f|`.
#' @param max_iter Largest number of iterations. The default, `NULL`, is `200 + 20 (n + k)`, with `k` inequalities.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{y}{multipliers of the equations}
#'   \item{z}{multipliers of the inequalities: never negative, zero where `C x < d`}
#'   \item{value}{`f(x)`}
#'   \item{iterations}{iterations performed}
#'   \item{evaluations}{calls of `f`}
#'
#'   The multipliers satisfy `gradient(x) + A'y + C'z = 0`.
#' @section Errors:
#' `absp_incompatible`: no point satisfies the constraints; [absp_feasible()] gives a proof. `absp_unbounded`: `f`
#' decreases without limit starting from the `x` in the `result` of the error. `absp_not_converged`: the `result` is the last
#' point, and the message says why the method stopped. See [absp_errors]. An error raised by `f` or `gradient` reaches
#' the caller unchanged.
#' @examples
#' # The largest entropy of three probabilities with mean 2.5
#' absp_minimize(
#'   function(p) sum(p * log(p)), c(0.2, 0.2, 0.6), function(p) log(p) + 1,
#'   A = rbind(1, 1:3), b = c(1, 2.5),
#'   C = -diag(3), d = rep(-1e-9, 3) # p >= 1e-9, so that the logarithm exists
#' )
#' @export
absp_minimize <- function(f, x0, gradient = NULL, A = NULL, b = NULL, C = NULL, d = NULL, tol = 1e-7, max_iter = NULL) {
  as_function(f, "f")
  start <- as_start(x0)
  n <- length(start$x)
  equations <- as_constraints(A, b, n, c("A", "b"))
  inequalities <- as_constraints(C, d, n, c("C", "d"))
  value <- function(x, unused) {
    names(x) <- start$names
    as_values(f(x), "f", 1L)
  }
  slope <- if (!is.null(gradient)) {
    as_function(gradient, "gradient")
    function(x, unused) {
      names(x) <- start$names
      as_values(gradient(x), "gradient", n)
    }
  }
  answer <- .Call(
    bind_minimize, value, slope, equations[[1]], equations[[2]], inequalities[[1]], inequalities[[2]], start$x,
    as_positive(tol), as_limit(max_iter)
  )
  result <- list(
    x = with_names(answer$x, start$names), y = answer$y, z = answer$z, value = answer$value,
    iterations = answer$iterations, evaluations = answer$evaluations
  )
  check_status(answer, if (answer$status != 1L) result) # without a feasible point there is nothing to return
  result
}

#' Minimum of a function of many unknowns with a sparse Hessian
#'
#' Minimises `f(x)`, a smooth function of `n` unknowns without constraints, when most elements of its Hessian are known to be
#' zero, by a trust-region method. Each step costs a few products with a sparse matrix, so tens of thousands of
#' unknowns are possible. The point found is stationary, usually a *local* minimum. With few unknowns, or with constraints, use
#' [absp_minimize()].
#'
#' If `f` is not defined at a point it may return `NaN`: the step is then shortened, and `gradient` is not called there.
#'
#' @inheritParams absp_minimize
#' @param x0 Starting point, a vector of `n` elements. Its names, if any, are also given to the `x` that `f` receives.
#' @param gradient Function: `gradient(x)` returns the `n` derivatives.
#' @param pattern Which elements of the Hessian can be different from zero, an `n` x `n` matrix: those stored in a sparse matrix
#'   of the package Matrix, or those different from zero in an ordinary one. The values do not matter. The diagonal is added if
#'   missing.
#' @param method How the Hessian is approximated. `"explicit"` and `"least_change"` correct it at each iteration as
#'   [absp_sparse_secant()], with one gradient. `"differences"` needs fewer iterations and, at each of them, as many gradients
#'   more as the pattern requires (3 if tridiagonal): it is convenient when gradients are cheap.
#' @param tol The point is stationary when the largest derivative is at most `tol` times that at `x0`, or `tol` if the latter
#'   is below 1.
#' @param max_iter Largest number of iterations. The default, `NULL`, is 1000.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{value}{`f(x)`}
#'   \item{gradient}{the derivatives at `x`}
#'   \item{iterations}{iterations performed}
#'   \item{evaluations}{calls of `f` and `gradient`}
#' @section Errors:
#' `absp_not_converged`: the `result` of the error is the best point found, and the message says why the method stopped; also
#' when `f` has no minimum. See [absp_errors]. An error raised by `f` or `gradient` reaches the caller unchanged.
#' @examplesIf requireNamespace("Matrix", quietly = TRUE)
#' # Broyden's tridiagonal function in 1000 unknowns, whose minimum is 0
#' n <- 1000
#' r <- function(x) (3 - 2 * x) * x - c(0, x[-n]) - 2 * c(x[-1], 0) + 1
#' f <- function(x) sum(r(x)^2)
#' gradient <- function(x) {
#'   v <- r(x)
#'   2 * ((3 - 4 * x) * v - c(v[-1], 0) - 2 * c(0, v[-n]))
#' }
#' pattern <- Matrix::bandSparse(n, k = -2:2) # each term contains three consecutive unknowns
#' result <- absp_sparse_minimize(f, rep(-1, n), gradient, pattern)
#' result$value
#' result$evaluations
#' @export
absp_sparse_minimize <- function(f, x0, gradient, pattern, method = "explicit", tol = 1e-7, max_iter = NULL) {
  as_function(f, "f")
  as_function(gradient, "gradient")
  start <- as_start(x0)
  n <- length(start$x)
  # "definite" and "general" are not for this function, but the library counts them.
  hessians <- c(explicit = 0L, least_change = 1L, differences = 4L)
  code <- hessians[[as_choice(method, names(hessians), "method") + 1L]]
  pattern <- as_rows(pattern, "pattern")
  if (pattern$m != n || pattern$n != n) wrong("pattern must have %d rows and columns, not %d x %d", n, pattern$m, pattern$n)
  value <- function(x, unused) {
    names(x) <- start$names
    as_values(f(x), "f", 1L)
  }
  slope <- function(x, unused) {
    names(x) <- start$names
    as_values(gradient(x), "gradient", n)
  }
  answer <- .Call(bind_sparse_minimize, code, pattern, value, slope, start$x, as_positive(tol), as_limit(max_iter))
  result <- list(
    x = with_names(answer$x, start$names), value = answer$value, gradient = with_names(answer$gradient, start$names),
    iterations = answer$iterations, evaluations = answer$evaluations
  )
  check_status(answer, result)
  result
}
