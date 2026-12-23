# Common tools of the tests.  Every file fixes the seed, so that a failure can be repeated.

normal <- function(m, n) matrix(rnorm(m * n), m, n)

# Random m x n matrix of rank r.
low_rank <- function(m, n, r) normal(m, r) %*% normal(r, n)

# Random symmetric positive definite matrix.
positive_definite <- function(n) crossprod(normal(n, n)) + diag(n)

# Pseudoinverse from the singular values: the reference for minimum norm and least squares.
pseudoinverse <- function(A, tol = 1e-10) {
  s <- svd(A)
  keep <- s$d > tol * max(s$d, 0)
  s$v[, keep, drop = FALSE] %*% (t(s$u[, keep, drop = FALSE]) / s$d[keep])
}

# Largest absolute difference below a bound.
expect_close <- function(x, y, tol) expect_lte(max(abs(x - y), 0), tol)

# The error that an expression gives.
error_of <- function(expression) tryCatch({ expression; NULL }, error = identity)
