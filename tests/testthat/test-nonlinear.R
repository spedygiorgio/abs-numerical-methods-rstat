# Nonlinear equations and nonlinear least squares.

nonlinear_methods <- c("implicit_lu", "huang", "newton", "quasi_newton")

# Broyden's tridiagonal function and its derivatives.
broyden <- function(x) (3 - 2 * x) * x + 1 - c(0, x[-length(x)]) - 2 * c(x[-1], 0)
broyden_jacobian <- function(x) {
  n <- length(x)
  J <- diag(3 - 4 * x)
  J[cbind(2:n, 1:(n - 1))] <- -1
  J[cbind(1:(n - 1), 2:n)] <- -2
  J
}

test_that("every method, whole and one equation at a time", {
  x0 <- rep(-1, 8)
  for (method in nonlinear_methods) for (safeguards in c(TRUE, FALSE)) for (J in list(NULL, broyden_jacobian)) {
    calls <- 0
    counted <- function(x) {
      calls <<- calls + 1
      broyden(x)
    }
    r <- absp_nonlinear(counted, x0, J, method, safeguards = safeguards)
    expect_lte(max(abs(broyden(r$x))), 1e-10)
    expect_equal(r$residual, max(abs(broyden(r$x))))
    expect_equal(r$evaluations, calls)
    single <- absp_nonlinear(
      function(i, x) broyden(x)[i], x0, if (!is.null(J)) function(i, x) J(x)[i, ], method,
      componentwise = TRUE, safeguards = safeguards
    )
    expect_identical(single$x, r$x)
    expect_identical(single$iterations, r$iterations)
  }
})

test_that("rows and columns of the derivatives are not exchanged", {
  A <- rbind(c(1, 2, 0), c(0, 1, 5), c(3, 0, 1))
  r <- absp_nonlinear(function(x) A %*% x - c(3, 6, 4), c(a = 0, b = 0, c = 0), function(x) A, "newton")
  expect_equal(r$x, c(a = 1, b = 1, c = 1)) # Newton solves a linear system in one step
  expect_identical(r$iterations, 1L)
})

test_that("the functions receive the names of the starting point", {
  f <- function(x) c(x[["p"]] - 1, x[["p"]] * x[["q"]] - 2)
  J <- function(x) rbind(c(1, 0), c(x[["q"]], x[["p"]]))
  expect_equal(absp_nonlinear(f, c(p = 3, q = 3), J)$x, c(p = 1, q = 2))
  expect_equal(absp_nonlinear_lstsq(f, c(p = 3, q = 3), J)$x, c(p = 1, q = 2), tolerance = 1e-7)
})

test_that("no solution, and points where the function is not defined", {
  e <- error_of(absp_nonlinear(function(x) x^2 + 1, 1))
  expect_s3_class(e, "absp_not_converged")
  expect_lt(abs(e$result$x), 1e-3) # where the function is smallest
  expect_equal(e$result$residual, 1)
  # From 10 the full step goes below zero, where log() gives NaN.
  expect_equal(suppressWarnings(absp_nonlinear(log, 10))$x, 1)
})

test_that("errors, warnings and jumps of the functions of the user", {
  mine <- structure(class = c("mine", "error", "condition"), list(message = "stop here", call = NULL))
  # The error arrives as it is, whichever function raises it and however far the computation has gone.
  for (last in c(1, 2, 7)) {
    calls <- 0
    f <- function(x) {
      calls <<- calls + 1
      if (calls == last) stop(mine)
      broyden(x)
    }
    expect_identical(error_of(absp_nonlinear(f, rep(-1, 8))), mine)
    calls <- 0
    expect_identical(error_of(absp_nonlinear_lstsq(f, rep(-1, 8))), mine)
    calls <- 0
    expect_identical(error_of(absp_krylov(function(x) if ((calls <<- calls + 1) == last) stop(mine) else x * 1:9, rep(1, 9), "cg")), mine)
  }
  expect_identical(error_of(absp_nonlinear(broyden, rep(-1, 8), function(x) stop(mine))), mine)
  # Not only errors can jump out: here callCC() leaves the computation with a value.
  closed <- FALSE
  leave <- function() {
    on.exit(closed <<- TRUE)
    callCC(function(k) absp_nonlinear(function(x) k("left"), 1))
  }
  expect_identical(leave(), "left")
  expect_true(closed)
  # A warning does not stop the computation.
  careful <- function(x) {
    warning("careful")
    x - 1
  }
  expect_equal(suppressWarnings(absp_nonlinear(careful, 5))$x, 1)
  # The library works as before after all this, garbage collection included.
  for (i in 1:200) error_of(absp_nonlinear(function(x) stop(mine), 1))
  gc()
  expect_equal(absp_nonlinear(function(x) x - 1, 5)$x, 1)
})

test_that("a function that calls the library again", {
  A <- rbind(c(2, 1), c(1, 3))
  r <- absp_nonlinear(function(x) absp_solve(A, x^3)$x - absp_solve(A, c(8, 27))$x, c(1.5, 2.5))
  expect_equal(r$x, c(2, 3))
  inner <- function(a) absp_nonlinear(function(x) x^2 - a, a)$x # square root
  expect_equal(absp_nonlinear(function(x) inner(x) - 3, 5)$x, 9)
})

test_that("wrong arguments", {
  expect_error(absp_nonlinear(function(x) 1:3, 1:2), "f must return 2 numbers, not 3")
  expect_error(absp_nonlinear(function(x) x * 1i, 1:2), "f must return real numbers, not complex")
  expect_error(absp_nonlinear(broyden, 1:3, function(x) diag(2)), "jacobian must return a matrix with 3 rows")
  expect_error(absp_nonlinear(broyden, 1:3, method = "brown"), "method must be one of")
  expect_error(absp_nonlinear(broyden, numeric()), "empty")
  expect_error(absp_nonlinear("broyden", 1:3), "f must be a function")
  expect_error(absp_nonlinear(broyden, c(1, NA)), "x0 contains NA")
  expect_error(absp_nonlinear_lstsq(broyden, 1:3, broyden, broyden), "not both")
  expect_error(absp_nonlinear_lstsq(function(x) NULL, 1:3), "not empty")
})

times <- seq(0, 2, length.out = 12)
data_points <- 2 * exp(1.1 * times) + 0.3 * cos(9 * times) # no exact fit
model_residuals <- function(p) p[1] * exp(p[2] * times) - data_points
model_derivatives <- function(p) cbind(exp(p[2] * times), p[1] * times * exp(p[2] * times))

test_that("nonlinear least squares", {
  best <- unname(coef(nls(data_points ~ a * exp(b * times), start = list(a = 2, b = 1), control = list(tol = 1e-9))))
  for (method in c("predicted", "refreshed", "gauss_newton")) {
    results <- list(
      absp_nonlinear_lstsq(model_residuals, c(1, 1), method = method),
      absp_nonlinear_lstsq(model_residuals, c(1, 1), model_derivatives, method = method),
      absp_nonlinear_lstsq(model_residuals, c(1, 1), jvp = function(p, d) model_derivatives(p) %*% d, method = method)
    )
    for (r in results) {
      expect_equal(r$x, best, tolerance = 1e-6)
      expect_equal(r$sum_squares, sum(model_residuals(r$x)^2))
    }
  }
  e <- error_of(absp_nonlinear_lstsq(model_residuals, c(1, 0), max_iter = 1))
  expect_s3_class(e, "absp_not_converged")
  expect_length(e$result$x, 2)
  expect_error(absp_nonlinear_lstsq(model_residuals, c(1, 1), function(p) t(model_derivatives(p))), "12 rows and 2 columns")
})
