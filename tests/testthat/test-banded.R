# Band matrices, compared with base R.

# A random matrix of the form of absp_banded_solve(), and its parts.
bordered <- function(m, n, kl, ku, q, p) {
  A <- matrix(runif(m * n, -1, 1), m, n)
  B <- A[seq_len(m - q), seq_len(n - p), drop = FALSE]
  d <- col(B) - row(B)
  B[d < -kl | d > ku] <- 0
  A[seq_len(m - q), seq_len(n - p)] <- B
  AB <- matrix(0, kl + ku + 1, n - p)
  AB[cbind(ku + 1 - d[B != 0], col(B)[B != 0])] <- B[B != 0]
  list(A = A, AB = AB, last_cols = A[seq_len(m - q), n - p + seq_len(p), drop = FALSE], last_rows = A[m - q + seq_len(q), , drop = FALSE])
}

test_that("band matrices with a border, every shape", {
  set.seed(1)
  for (s in list(c(30, 30), c(20, 33), c(33, 20), c(1, 1), c(4, 2))) {
    for (i in 1:10) {
      k <- sample(0:4, 2, replace = TRUE)
      q <- sample(0:min(s[1], 3), 1)
      p <- sample(0:min(s[2], 3), 1)
      M <- bordered(s[1], s[2], k[1], k[2], q, p)
      b <- drop(M$A %*% rnorm(s[2]))
      r <- absp_banded_solve(k[1], k[2], M$AB, b, M$last_cols, M$last_rows)
      expect_close(M$A %*% r$x, b, 1e-6 * (1 + max(abs(r$x))))
      # The rows one at a time: the same operations, so the same numbers.
      expect_identical(absp_banded_rows(function(i) M$A[i, ], b, k[1], k[2], s[2], q, p), r)
    }
  }
})

test_that("a singular band, and a matrix full below the diagonal", {
  set.seed(2)
  n <- 102
  A <- matrix(0, n, n)
  A[abs(row(A) - col(A)) == 1] <- 1
  A[, n] <- rnorm(n)
  A[n, ] <- rnorm(n)
  x <- rnorm(n)
  r <- absp_banded_solve(1, 1, rbind(rep(1, n - 1), 0, 1), A %*% x, A[-n, n], A[n, , drop = FALSE])
  expect_identical(r$rank, 102L)
  expect_close(r$x, x, 1e-11)

  A <- matrix(runif(n^2, -1, 1) / 10, n, n) + diag(3, n)
  A[col(A) > row(A) + 1] <- 0
  asked <- integer()
  r <- absp_banded_rows(function(i) {
    asked <<- c(asked, i)
    A[i, seq_len(min(n, i + 1))]
  }, A %*% x, kl = n, ku = 1)
  expect_close(r$x, x, 1e-12)
  expect_identical(asked, seq_len(n))
})

test_that("band matrices: errors", {
  AB <- rbind(c(0, 1), c(1, 1), c(1, 0))
  expect_identical(absp_banded_solve(1, 1, AB, c(2, 2))$rank, 1L)
  e <- error_of(absp_banded_solve(1, 1, AB, c(2, 3)))
  expect_s3_class(e, "absp_incompatible")
  expect_null(e$result)
  expect_error(absp_banded_solve(-1, 1, AB, c(2, 2)), "kl must be a whole number")
  expect_error(absp_banded_solve(1, 2, AB, c(2, 2)), "AB must have 4 rows")
  expect_error(absp_banded_solve(1, 1, AB, c(2, 2), last_cols = 1), "last_cols must have 2 rows")
  expect_error(absp_banded_solve(1, 1, AB, c(2, 2), last_rows = matrix(1)), "last_rows must have 2 columns")
  expect_error(absp_banded_solve(1, 1, AB, 2, last_rows = matrix(1, 2, 2)), "last_rows has 2 rows")
  # An error of the function arrives with its class.
  mine <- structure(class = c("mine", "error", "condition"), list(message = "stop here", call = NULL))
  expect_error(absp_banded_rows(function(i) stop(mine), 1:2, 1, 1), class = "mine")
  expect_error(absp_banded_rows(function(i) 1:3, 1:2, 1, 1), "at most 2 numbers")
  expect_error(absp_banded_rows(function(i) "a", 1:2, 1, 1), "real numbers")
  expect_error(absp_banded_rows(function(i) 1, 1:2, 1, 1, border_cols = 3), "larger than the matrix")
  expect_s3_class(error_of(absp_banded_rows(function(i) NA_real_, 1:2, 1, 1)), "absp_not_converged")
  expect_identical(absp_banded_rows(function(i) 1, numeric(), 0, 0), list(x = numeric(), rank = 0L))
})

test_that("least squares and minimum norm for a staircase", {
  set.seed(3)
  pinv <- function(A) {
    s <- svd(A)
    k <- s$d > 1e-10
    s$v[, k, drop = FALSE] %*% (t(s$u[, k, drop = FALSE]) / s$d[k])
  }
  for (s in list(c(60, 25), c(25, 60), c(30, 30))) {
    for (i in 1:10) {
      A <- matrix(0, s[1], s[2])
      first <- (seq_len(s[1]) - 1) * s[2] %/% s[1] + 1
      near <- col(A) >= first & col(A) < first + 4
      A[near] <- round(runif(sum(near), -1.4, 1.4)) # of integers: often of deficient rank
      P <- pinv(A)
      b <- rnorm(s[1])
      r <- absp_sparse_lstsq(A, b)
      expect_identical(r$rank, sum(svd(A)$d > 1e-10))
      expect_close(r$x, P %*% b, 1e-8 * (1 + max(abs(r$x))))
      expect_equal(r$residual, sqrt(sum((A %*% r$x - b)^2)))
      x <- drop(P %*% b)
      m <- absp_sparse_minnorm(A, A %*% x)
      expect_identical(m$rank, r$rank)
      expect_close(m$x, x, 1e-8 * (1 + max(abs(x))))
    }
  }
  expect_equal(absp_sparse_lstsq(cbind(p = c(1, 1, 0), q = c(0, 1, 1)), c(1, 0, 1))$x, c(p = 1 / 3, q = 1 / 3))
  expect_s3_class(error_of(absp_sparse_minnorm(rbind(c(1, 1), c(2, 2)), c(1, 3))), "absp_incompatible")
  expect_error(absp_sparse_lstsq(diag(2), 1:3), "b must have 2 elements")
})
