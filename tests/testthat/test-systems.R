# Linear systems, least squares, rank and null space, compared with the singular values of base R.

shapes <- list(c(1, 1), c(5, 5), c(90, 90), c(120, 50), c(50, 120), c(200, 3), c(3, 200))

test_that("full rank, every shape, vectors and matrices", {
  set.seed(1)
  for (shape in shapes) {
    m <- shape[1]
    n <- shape[2]
    A <- normal(m, n)
    for (columns in 0:3) {
      known <- if (columns == 0) rnorm(n) else normal(n, columns)
      b <- A %*% known # compatible by construction
      if (columns == 0) b <- drop(b)
      best <- pseudoinverse(A) %*% b
      for (f in list(absp_solve, absp_minnorm, absp_lstsq)) {
        r <- f(A, b)
        expect_identical(r$rank, as.integer(min(m, n)))
        expect_identical(dim(r$x), dim(known))
        expect_length(r$x, length(known))
        expect_close(A %*% r$x, b, 1e-9)
      }
      expect_close(absp_minnorm(A, b)$x, best, 1e-8)
      expect_close(absp_lstsq(A, b)$x, best, 1e-8)
    }
  }
})

test_that("a basic solution has zeros", {
  set.seed(2)
  r <- absp_solve(normal(4, 10), rnorm(4))
  expect_identical(r$rank, 4L)
  expect_lte(sum(r$x != 0), 4)
})

test_that("deficient rank", {
  set.seed(3)
  for (s in list(c(30, 30, 7), c(60, 20, 12), c(20, 60, 12), c(150, 150, 100))) {
    m <- s[1]
    n <- s[2]
    r <- s[3]
    A <- low_rank(m, n, r)
    b <- drop(A %*% rnorm(n))
    for (f in list(absp_solve, absp_minnorm)) {
      found <- f(A, b)
      expect_equal(found$rank, r)
      expect_close(A %*% found$x, b, 1e-7)
    }
    expect_close(absp_minnorm(A, b)$x, pseudoinverse(A) %*% b, 1e-7)

    noisy <- rnorm(m) # not in the range of A: only a best fit exists
    fit <- absp_lstsq(A, noisy)
    expect_equal(fit$rank, r)
    expect_close(fit$x, pseudoinverse(A) %*% noisy, 1e-7)
    expect_error(absp_solve(A, noisy), class = "absp_incompatible")
    expect_error(absp_minnorm(A, noisy), class = "absp_incompatible")

    Z <- absp_nullspace(A)
    expect_equal(absp_rank(A), r)
    expect_equal(dim(Z), c(n, n - r))
    expect_close(A %*% Z, 0, 1e-8)
    expect_equal(sum(svd(Z)$d > 1e-8), n - r)
  }
})

test_that("contradictions are errors that carry the partial result", {
  A <- rbind(c(1, 1, 1), c(2, 2, 2), c(1, -1, 0))
  for (f in list(absp_solve, absp_minnorm)) {
    e <- error_of(f(A, c(3, 7, 0)))
    expect_s3_class(e, c("absp_incompatible", "absp_error", "error", "condition"), exact = TRUE)
    expect_match(conditionMessage(e), "incompatible")
    expect_identical(e$result$rank, 2L)
    expect_equal(e$result$x[1], e$result$x[2]) # the independent equation x1 - x2 = 0 holds
  }
  # With several right-hand sides one that is incompatible is enough.
  expect_error(absp_solve(A, cbind(c(3, 6, 0), c(3, 7, 0))), class = "absp_incompatible")
})

test_that("tolerances", {
  A <- rbind(c(1, 0), c(1, 1e-6))
  expect_identical(absp_rank(A), 2L)
  expect_identical(absp_rank(A, dep_tol = 1e-3), 1L)
  b <- c(1, 1.0001)
  expect_identical(absp_solve(A, b, dep_tol = 1e-3, res_tol = 1e-2)$rank, 1L)
  expect_error(absp_solve(A, b, dep_tol = 1e-3), class = "absp_incompatible")
  expect_identical(absp_lstsq(A, b, dep_tol = 0)$rank, 2L)
})

test_that("the arguments are not modified", {
  set.seed(4)
  A <- normal(20, 30)
  b <- rnorm(20)
  A0 <- A + 0
  b0 <- b + 0
  for (f in list(absp_solve, absp_minnorm, absp_lstsq, absp_lstsq_refined)) f(A, b)
  absp_nullspace(A)
  expect_identical(A, A0)
  expect_identical(b, b0)
})

test_that("integers, logicals, data frames and names", {
  A <- data.frame(p = c(2L, 1L), q = c(1L, -1L))
  expect_equal(absp_solve(A, c(5L, 1L))$x, c(p = 2, q = 1))
  X <- absp_solve(A, cbind(first = c(5, 1), second = c(3, 0)))$x
  expect_identical(dimnames(X), list(c("p", "q"), c("first", "second")))
  expect_identical(rownames(absp_nullspace(cbind(u = 1, v = 1))), c("u", "v"))
  expect_equal(absp_solve(diag(2) == 1, c(1, 2))$x, c(1, 2))
})

test_that("empty problems", {
  for (s in list(c(0, 0), c(0, 3), c(3, 0))) {
    A <- matrix(0, s[1], s[2])
    for (f in list(absp_solve, absp_minnorm, absp_lstsq)) {
      expect_identical(f(A, numeric(s[1])), list(x = numeric(s[2]), rank = 0L))
      expect_identical(dim(f(A, matrix(0, s[1], 0))$x), as.integer(c(s[2], 0)))
    }
    expect_equal(abs(absp_nullspace(A)), diag(s[2]))
  }
})

test_that("wrong arguments", {
  I <- diag(2)
  for (f in list(absp_solve, absp_minnorm, absp_lstsq, absp_lstsq_refined)) {
    expect_error(f(c(1, 2), c(1, 2)), "A must be a matrix")
    expect_error(f(I, 1:3), "b must have 2 elements, not 3")
    expect_error(f(I, t(1:2)), "b must have 2 rows, not 1")
    expect_error(f(cbind(c(1, 0), c(NA, 1)), 1:2), "A contains NA")
    expect_error(f(I, c(1, Inf)), "b contains NA, NaN or inf")
    expect_error(f(I, c("1", "2")), "real numbers")
    expect_error(f(I, factor(1:2)), "factor")
    expect_error(f(I, 1:2, dep_tol = -1), "dep_tol")
    expect_error(f(I, 1:2, dep_tol = c(1, 2)), "dep_tol")
  }
})

test_that("complex matrices", {
  set.seed(7)
  random <- function(m, n) matrix(complex(real = rnorm(m * n), imaginary = rnorm(m * n)), m, n)
  for (s in list(c(1, 1, 1), c(70, 70, 70), c(90, 40, 40), c(40, 90, 40), c(60, 50, 20))) {
    m <- s[1]
    n <- s[2]
    r <- s[3]
    A <- random(m, r) %*% random(r, n)
    s <- svd(A)
    keep <- seq_len(r)
    inverse <- s$v[, keep, drop = FALSE] %*% (Conj(t(s$u[, keep, drop = FALSE])) / s$d[keep])
    b <- A %*% random(n, 2)
    for (f in list(absp_solve, absp_minnorm, absp_lstsq)) {
      found <- f(A, b)
      expect_equal(found$rank, r)
      expect_lt(max(Mod(A %*% found$x - b)), 1e-7)
      expect_identical(f(A, b[, 1])$x, f(A, b[, 1, drop = FALSE])$x[, 1])
    }
    expect_lt(max(Mod(absp_minnorm(A, b)$x - inverse %*% b)), 1e-7)
    noisy <- random(m, 1)
    expect_lt(max(Mod(absp_lstsq(A, noisy)$x - inverse %*% noisy)), 1e-7)
    if (r < m) expect_error(absp_solve(A, noisy), class = "absp_incompatible")
    Z <- absp_nullspace(A)
    expect_equal(absp_rank(A), r)
    expect_equal(dim(Z), c(n, n - r))
    expect_lt(max(Mod(A %*% Z), 0), 1e-8) # nothing is conjugated
  }
  # One complex argument is enough.
  I <- diag(2)
  expect_equal(absp_solve(I, c(1i, 2))$x, c(1i, 2))
  expect_equal(absp_solve(I * 1i, 1:2)$x, c(-1i, -2i))
  expect_equal(absp_solve(data.frame(p = c(1i, 0), q = 0:1), 1:2)$x, c(p = -1i, q = 2 + 0i))
  expect_error(absp_solve(I * 1i, c(1, NA)), "b contains NA")
  # The other functions are for real numbers.
  expect_error(absp_lstsq_refined(I * 1i, 1:2), "complex")
  expect_error(absp_kkt(I * 1i, 1:2), "complex")
})

# Hilbert matrix multiplied by a common multiple of its denominators: integers, exact in a double.
hilbert <- function(n, multiple) multiple / outer(1:n, 1:n, function(i, j) i + j - 1)

test_that("refined solutions are correct to the last digits", {
  set.seed(5)
  # Condition numbers 1.6e4, 1.5e10, 1.6e13.
  for (case in list(c(4, 420), c(8, 360360), c(10, 232792560))) {
    n <- case[1]
    H <- hilbert(n, case[2])
    x <- matrix(sample(1:8, 2 * n, TRUE), n)
    noise <- matrix(sample(-1000:1000, 2 * n, TRUE), n)
    # Square; least squares, with a residual orthogonal to the columns; minimum norm, with two equal halves.
    problems <- list(
      list(H, H %*% x, x),
      list(rbind(H, H), rbind(H %*% x + noise, H %*% x - noise), x),
      list(cbind(H, H), 2 * H %*% x, rbind(x, x))
    )
    for (p in problems) {
      r <- absp_lstsq_refined(p[[1]], p[[2]])
      expect_lte(max(abs(r$x / p[[3]] - 1)), 1e-15)
      expect_equal(r$rank, n)
      expect_length(r$change, 2)
    }
  }
})

test_that("refined: ordinary and singular matrices", {
  set.seed(6)
  A <- normal(30, 7)
  b <- rnorm(30)
  r <- absp_lstsq_refined(A, b)
  expect_lt(r$change, 1e-13)
  expect_close(r$x, qr.solve(A, b), 1e-13)
  singular <- low_rank(30, 7, 5)
  e <- error_of(absp_lstsq_refined(singular, b))
  expect_s3_class(e, "absp_not_converged")
  expect_identical(e$result$rank, 5L)
  expect_true(is.nan(e$result$change))
  expect_close(e$result$x, absp_lstsq(singular, b)$x, 1e-10)
})

test_that("information", {
  info <- absp_library_info()
  expect_identical(info$blas, "external BLAS")
  # The first two numbers of the package are those of the library.
  ours <- unlist(packageVersion("abspack"))[1:2]
  expect_identical(ours, unlist(numeric_version(info$version))[1:2])
})
