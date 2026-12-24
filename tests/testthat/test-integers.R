# Integer systems and Hermite form.  All the comparisons are exact.

reductions <- c("each step", "at end", "never")

test_that("all the solutions, against a search among the vectors with small entries", {
  box <- t(as.matrix(expand.grid(-6:6, -6:6, -6:6)))
  for (reduction in reductions) {
    set.seed(1)
    outcomes <- character()
    for (trial in 0:59) {
      A <- matrix(sample(-4:4, 6, TRUE), 2)
      b <- sample(-4:4, 2, TRUE)
      if (trial %% 4 == 0) { # dependent rows, with right-hand sides that agree or not
        A[2, ] <- 2 * A[1, ]
        b[2] <- 2 * b[1] + trial %% 8
      }
      found <- box[, colSums(A %*% box != b) == 0, drop = FALSE]
      r <- tryCatch(absp_isolve(A, b, reduction), absp_incompatible = identity)
      if (inherits(r, "error")) {
        expect_identical(ncol(found), 0L)
        outcomes <- union(outcomes, class(r)[1])
        next
      }
      outcomes <- union(outcomes, "solved")
      expect_true(all(A %*% r$x == b) && all(A %*% r$nullspace == 0))
      expect_identical(dim(r$nullspace), c(3L, 3L - r$rank))
      # Every solution found is x + N q with q integer.
      if (r$rank < 3 && ncol(found)) {
        q <- round(pseudoinverse(r$nullspace) %*% (found - r$x))
        expect_true(all(r$x + r$nullspace %*% q == found))
      }
    }
    expect_setequal(outcomes, c("solved", "absp_incompatible", "absp_no_integer_solution"))
  }
})

test_that("large results are texts with all the digits", {
  skip_if_not_installed("gmp")
  # Exact product of matrices of integers, given as numbers or as texts.
  times <- function(A, B) {
    big <- function(M) matrix(as.character(M), nrow(M))
    A <- big(A)
    B <- big(B)
    out <- matrix("", nrow(A), ncol(B))
    for (i in seq_len(nrow(A))) for (j in seq_len(ncol(B))) {
      out[i, j] <- as.character(sum(gmp::as.bigz(A[i, ]) * gmp::as.bigz(B[, j])))
    }
    out
  }
  set.seed(2)
  A <- matrix(sample(-99:99, 240, TRUE), 12)
  b <- A %*% sample(-9:9, 20, TRUE)
  M <- matrix(sample(-99:99, 225, TRUE), 15)
  for (reduction in reductions) {
    r <- absp_isolve(A, drop(b), reduction)
    expect_identical(r$rank, 12L)
    expect_identical(times(A, cbind(r$x)), matrix(as.character(b)))
    expect_true(all(times(A, r$nullspace) == "0"))

    h <- absp_hermite(M, reduction)
    expect_type(h$L, "character")
    expect_identical(h$pivot_rows, 1:15)
    expect_identical(times(M, h$U), h$L)
    expect_true(all(h$L[upper.tri(h$L)] == "0"))
    # The product of the diagonal is the determinant.
    product <- prod(gmp::as.bigz(diag(h$L)))
    expect_true(product > gmp::as.bigz(2)^63)
    expect_equal(as.double(product) / abs(det(M)), 1, tolerance = 1e-10)
  }
})

test_that("Hermite form of deficient rank", {
  A <- rbind(c(2, 4, 6), c(1, 2, 3), c(0, 3, 5))
  h <- absp_hermite(A)
  expect_identical(h$rank, 2L)
  expect_identical(h$pivot_rows, c(1L, 3L))
  expect_true(all(A %*% h$U == cbind(h$L, 0)))
  expect_identical(dim(absp_hermite(matrix(0, 2, 3))$L), c(2L, 0L))
})

test_that("empty system", {
  r <- absp_isolve(matrix(0, 0, 2), numeric())
  expect_identical(r$x, c(0, 0))
  expect_equal(abs(det(r$nullspace)), 1)
  expect_identical(r$rank, 0L)
})

test_that("messages name the row, counted from 1", {
  e <- error_of(absp_isolve(rbind(c(1, 0), c(0, 2)), c(1, 3)))
  expect_s3_class(e, "absp_no_integer_solution")
  expect_match(conditionMessage(e), "row 2")
  expect_no_match(conditionMessage(e), "counted from 0")
  e <- error_of(absp_isolve(rbind(c(1, 1), c(2, 2)), c(1, 3)))
  expect_s3_class(e, "absp_incompatible")
  expect_false(inherits(e, "absp_no_integer_solution"))
  expect_match(conditionMessage(e), "row 2")
})

test_that("accepted and refused numbers", {
  expected <- absp_isolve(cbind(u = 6, v = 10), 4)
  expect_named(expected$x, c("u", "v"))
  expect_identical(absp_isolve(cbind(u = 6L, v = 10L), 4L), expected)
  expect_identical(absp_isolve(cbind(u = "6", v = "+10"), "4"), expected)
  # 2^53 + 1, which is not a double.
  expect_identical(absp_isolve(matrix("1"), "9007199254740993")$x, "9007199254740993")
  expect_identical(absp_isolve(matrix("1"), "-9223372036854775808")$x, "-9223372036854775808")
  expect_identical(absp_isolve(matrix(1), 2^53)$x, 2^53)

  expect_error(absp_isolve(t(c(1, 2.5)), 1), "A must contain integers")
  expect_error(absp_isolve(t(c(1, NA)), 1), "A must contain integers")
  expect_error(absp_isolve(matrix("x"), 1), "A must contain integers")
  expect_error(absp_isolve(matrix(2^54), 1), "above 2\\^53")
  expect_error(absp_isolve(matrix("9223372036854775808"), 1), "A has entries that do not fit in 64 bits")
  expect_error(absp_isolve(t(1:2), 1:2), "b must have 1 elements")
  expect_error(absp_isolve(1:2, 1), "A must be a matrix")
  expect_error(absp_hermite(matrix(1), "LLL"), "reduction")
})

test_that("numbers of the package gmp", {
  skip_if_not_installed("gmp")
  A <- gmp::as.bigz(matrix(c(6, 10), 1))
  expect_identical(absp_isolve(A, gmp::as.bigz(4)), absp_isolve(t(c(6, 10)), 4))
})

independent_rows <- function(m, n, largest = 4) {
  repeat {
    A <- matrix(sample(-largest:largest, m * n, TRUE), m)
    if (absp_isolve(A, numeric(m))$rank == m) return(A)
  }
}

test_that("inequalities: every vector of a box has the form promised exactly when it is a solution", {
  for (size in list(c(1, 1), c(1, 2), c(2, 2), c(2, 3), c(3, 3))) {
    m <- size[1]
    n <- size[2]
    set.seed(10 * m + n)
    box <- unname(t(as.matrix(expand.grid(rep(list(-3:3), n)))))
    for (trial in 1:6) {
      A <- independent_rows(m, n, if (m < 3) 4 else 2)
      b <- sample(-6:6, m, TRUE)
      r <- absp_iinequalities(A, b, reduction = reductions[trial %% 3 + 1])
      D <- A %*% r$steps
      step <- D[cbind(1:m, 1:m)]
      expect_true(r$complete && all(step > 0) && all(D[row(D) != col(D)] == 0))
      expect_identical(dim(r$nullspace), c(as.integer(n), as.integer(n - m)))
      expect_true(all(A %*% r$nullspace == 0) && all(A %*% r$points <= b))
      # x = X_k - M eta + N q: then A X_k - A x = D eta, and what is left must be an integer combination of N.
      found <- numeric(ncol(box))
      for (k in seq_len(ncol(r$points))) {
        eta <- drop(A %*% r$points[, k]) - A %*% box
        whole <- colSums(eta %% step != 0) == 0 & colSums(eta < 0) == 0
        rest <- box - r$points[, k] + r$steps %*% (eta %/% step)
        q <- if (n > m) round(pseudoinverse(r$nullspace) %*% rest) else matrix(0, 0, ncol(box))
        found <- found + (whole & colSums(r$nullspace %*% q != rest) == 0)
      }
      expect_identical(found, as.numeric(colSums(A %*% box > b) == 0))
    }
  }
})

test_that("inequalities: many points, names, large numbers", {
  A <- rbind(c(u = 1000, v = 1), c(1, 1000))
  r <- absp_iinequalities(A, c(1500, -1))
  expect_false(r$complete)
  expect_identical(dim(r$points), 2:1)
  expect_identical(rownames(r$points), c("u", "v"))
  expect_true(all(A %*% r$points <= c(1500, -1)))
  r <- absp_iinequalities(rbind(c("4611686018427387904", "1", "0"), c("3", "2305843009213693952", "5")), c(1, -1))
  expect_type(r$nullspace, "character")
  expect_error(absp_iinequalities(matrix(1), 1, max_points = 0), "max_points")
  expect_error(absp_iinequalities(matrix(1), 1:2), "b must have 1 elements")
})

test_that("integer programs, against a search in a box", {
  for (n in 1:3) {
    set.seed(n)
    box <- unname(t(as.matrix(expand.grid(rep(list(-20:20), n)))))
    outcomes <- character()
    for (trial in 1:25) {
      A <- independent_rows(n, n)
      b <- sample(-6:6, n, TRUE)
      c <- if (trial %% 3) -drop(sample(0:3, n, TRUE) %*% A) else sample(-4:4, n, TRUE)
      r <- tryCatch(absp_ilp(A, b, c), absp_unbounded = identity)
      if (inherits(r, "error")) {
        r <- r$result
        expect_true(all(A %*% r$ray <= 0) && sum(c * r$ray) < 0 && is.null(r$bound))
        outcomes <- union(outcomes, "unbounded")
      } else {
        inside <- colSums(A %*% box > b) == 0
        expect_true(is.null(r$ray) && r$bound <= r$value && r$value <= min(c %*% box[, inside, drop = FALSE]))
        outcomes <- union(outcomes, "solved")
      }
      expect_true(all(A %*% r$x <= b) && r$value == sum(c * r$x))
      expect_named(r, c("x", "value", "bound", "ray"))
    }
    expect_setequal(outcomes, c("solved", "unbounded"))
  }
})

test_that("integer programs: errors", {
  A <- cbind(u = c(1000003, 0), v = c(1, 999983))
  e <- error_of(absp_ilp(A, c(7, 4), c(-1000003, -999984), max_steps = 1))
  expect_s3_class(e, "absp_not_converged")
  expect_match(conditionMessage(e), "max_steps")
  expect_named(e$result$x, c("u", "v"))
  expect_true(all(A %*% e$result$x <= c(7, 4)) && e$result$bound <= e$result$value)
  # The message is not lost when the results are too large for R: reading them calls the library again.
  e <- error_of(absp_ilp(t(c("1", "4611686018427387904")), 0, c("-4611686018427387904", "1")))
  expect_s3_class(e, "absp_unbounded")
  expect_match(conditionMessage(e), "minimum")
  expect_type(e$result$ray, "character")
  for (A in list(rbind(c(1, 2), c(2, 4)), rbind(1, 2))) {
    for (e in list(error_of(absp_ilp(A, c(1, 1), rep(1, ncol(A)))), error_of(absp_iinequalities(A, c(1, 1))))) {
      expect_s3_class(e, "absp_dependent_rows")
      expect_null(e$result)
    }
  }
  expect_error(absp_ilp(t(1:2), 1, 1), "c must have 2 elements")
  expect_error(absp_ilp(t(1:2), 1:2, 1:2), "b must have 1 elements")
  expect_error(absp_ilp(t(1:2), 1, c(1, 1.5)), "c must contain integers")
  expect_error(absp_ilp(t(1:2), 1, 1:2, max_steps = 0), "max_steps")
})
