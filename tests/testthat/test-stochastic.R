# Systems with a random right-hand side, against the formulas with the pseudoinverse.

test_that("solution of minimum variance", {
  set.seed(1)
  for (s in list(c(4, 9, 4), c(6, 6, 6), c(8, 10, 5), c(10, 4, 4))) {
    m <- s[1]
    n <- s[2]
    # b and its covariance lie in the range of A, so that the system has solutions.
    A <- low_rank(m, n, s[3])
    S <- A %*% positive_definite(n) %*% t(A)
    b <- drop(A %*% rnorm(n))
    mu <- rnorm(n)
    V <- positive_definite(n)
    r <- absp_stochastic(A, b, S, x_mean = mu, x_cov = V)
    P <- pseudoinverse(A)
    M <- diag(n) - P %*% A
    expect_equal(r$rank, s[3])
    expect_close(r$x, mu - P %*% (A %*% mu - b), 1e-8)
    expect_close(r$cov, M %*% V %*% t(M) + P %*% S %*% t(P), 1e-7 * max(abs(S)))
    # One outcome: x = x1 - G (A x1 - b) solves the system.
    x1 <- rnorm(n)
    outcome <- A %*% rnorm(n)
    expect_close(A %*% (x1 - r$G %*% (A %*% x1 - outcome)), outcome, 1e-8)
  }
})

test_that("conditional normal law", {
  set.seed(2)
  A <- normal(3, 7)
  b <- rnorm(3)
  mu <- rnorm(7)
  V <- 1e-9 * positive_definite(7) # small units: the rank must not depend on them
  r <- absp_stochastic(A, b, x_mean = mu, x_cov = V, conditional = TRUE)
  K <- V %*% t(A) %*% solve(A %*% V %*% t(A), tol = 0)
  expect_identical(r$rank, 3L)
  expect_close(r$x, mu + K %*% (b - A %*% mu), 1e-9)
  expect_close(r$cov, V - K %*% A %*% V, 1e-20)
})

test_that("no solution, wrong arguments, names", {
  A <- rbind(c(1, 1), c(1, 1))
  expect_error(absp_stochastic(A, c(2, 2), diag(2)), class = "absp_incompatible")
  expect_identical(absp_stochastic(A, c(2, 2))$rank, 1L)
  one <- cbind(u = 1, v = 1)
  expect_error(absp_stochastic(one, 2, conditional = TRUE), "x_cov is required")
  expect_error(absp_stochastic(one, 2, conditional = NA), "TRUE or FALSE")
  expect_error(absp_stochastic(one, 2, matrix(-1)))
  expect_error(absp_stochastic(one, 2, x_cov = rbind(c(1, 1), c(0, 1))), "x_cov must be symmetric")
  r <- absp_stochastic(one, 2, matrix(4))
  expect_equal(r$x, c(u = 1, v = 1))
  expect_equal(r$cov, matrix(1, 2, 2, dimnames = list(c("u", "v"), c("u", "v"))))
})
