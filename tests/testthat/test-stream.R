# Equations one at a time.

test_that("the three kinds", {
  for (kind in c("basic", "minnorm", "editable")) {
    set.seed(3)
    A <- normal(6, 9)
    b <- rnorm(6)
    s <- absp_stream(9, kind)
    expect_identical(list(s$n, s$kind, s$rank, s$x), list(9L, kind, 0L, numeric(9)))
    for (i in 1:6) {
      expect_true(s$add(A[i, ], b[i]))
      expect_close(A[1:i, , drop = FALSE] %*% s$x, b[1:i], 1e-11)
    }
    expect_identical(s$rank, 6L)
    if (kind == "minnorm") expect_close(s$x, pseudoinverse(A) %*% b, 1e-11)

    before <- s$x
    expect_false(s$add(A[1, ] - A[4, ], b[1] - b[4]))
    expect_error(s$add(A[1, ] - A[4, ], b[1] - b[4] + 1), class = "absp_incompatible")
    expect_identical(s$x, before) # the contradiction left no trace

    Z <- s$nullspace()
    expect_identical(dim(Z), c(9L, 3L))
    expect_close(A %*% Z, 0, 1e-11)
    expect_output(print(s), "6 independent equations in 9 unknowns")
  }
})

test_that("up to full rank", {
  s <- absp_stream(3)
  expect_identical(dim(s$nullspace()), c(3L, 3L))
  for (i in 1:3) s$add(diag(3)[i, ], i)
  expect_equal(s$x, c(1, 2, 3))
  expect_identical(dim(s$nullspace()), c(3L, 0L))
})

test_that("additions, removals and changes in random order, against a copy of the equations", {
  set.seed(5)
  n <- 10
  s <- absp_stream(n, "editable")
  A <- matrix(0, 0, n)
  b <- numeric()
  for (step in 1:600) {
    k <- length(b)
    choice <- runif(1)
    if (k < 3 || (k < n - 2 && choice < 0.3)) {
      a <- rnorm(n)
      beta <- rnorm(1)
      expect_true(s$add(a, beta))
      A <- rbind(A, a)
      b <- c(b, beta)
    } else if (choice < 0.55) {
      i <- sample(k, 1)
      s$remove(i)
      A <- A[-i, , drop = FALSE]
      b <- b[-i]
    } else if (choice < 0.75) { # another row in the place of row i
      i <- sample(k, 1)
      new <- rnorm(n)
      expect_null(s$rank_one(diag(k)[i, ], new - A[i, ]))
      A[i, ] <- new
    } else if (choice < 0.95) { # another column in the place of column j
      j <- sample(n, 1)
      new <- rnorm(k)
      expect_null(s$rank_one(new - A[, j], diag(n)[j, ]))
      A[, j] <- new
    } else {
      b <- rnorm(k)
      s$set_rhs(b)
    }
    x <- s$x
    expect_true(s$rank == length(b) && sum(x != 0) <= length(b)) # a basic solution
    expect_close(A %*% x, b, 1e-10 * (1 + max(abs(x))))
  }
  expect_close(A %*% s$nullspace(), 0, 1e-9)
})

test_that("an equation that becomes redundant", {
  s <- absp_stream(2, "editable")
  s$add(c(1, 0), 1)
  s$add(c(0, 1), 2)
  expect_error(s$rank_one(c(0, 1), c(1, -1)), class = "absp_incompatible") # the second would become x = 2
  expect_equal(s$x, c(1, 2))
  s$set_rhs(c(1, 1))
  expect_true(s$rank_one(c(0, 1), c(1, -1)) %in% 1:2) # now it becomes x = 1, like the first
  expect_identical(s$rank, 1L)
  expect_equal(s$x, c(1, 0))
})

test_that("wrong arguments", {
  for (n in list(0, -1, 2.5, NA, "2", c(1, 2))) expect_error(absp_stream(n), "n must be a whole number")
  expect_error(absp_stream(2, "huang"), "kind")
  expect_error(absp_stream(2, NA), "kind")
  s <- absp_stream(2)
  expect_error(s$add(1:3, 1), "a must have 2 elements")
  expect_error(s$add(1:2, NaN), "beta")
  expect_error(s$add(1:2, 1:2), "beta must have 1 elements")
  expect_identical(s$rank, 0L)
  expect_error(s$x <- c(1, 2))
  expect_error(s$other <- 1)
  for (kind in c("basic", "minnorm")) expect_error(absp_stream(2, kind)$remove(1), "editable")

  s <- absp_stream(2, "editable")
  s$add(c(1, 1), 1)
  expect_error(s$remove(2), "there is no equation 2")
  expect_error(s$remove(0), "i must be")
  expect_error(s$rank_one(1:2, 1:2), "u must have 1 elements")
  expect_error(s$set_rhs(1:2), "b must have 1 elements")
})

test_that("the memory is released, and a saved stream is recognised", {
  for (i in 1:50) absp_stream(300)
  gc() # the finalisers run here: a mistake would stop R
  s <- absp_stream(2)
  copy <- unserialize(serialize(s, NULL))
  expect_error(copy$add(1:2, 1), "another R session")
  expect_true(s$add(1:2, 1))
})
