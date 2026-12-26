# Quadratic and linear programming, inequalities.

# Strictly convex, with a known point that satisfies all the constraints.
random_problem <- function(n = 25, m = 4, k = 50) {
  A <- normal(m, n)
  C <- normal(k, n)
  inside <- rnorm(n)
  list(
    G = positive_definite(n), g = 50 * rnorm(n),
    A = A, b = drop(A %*% inside), C = C, d = drop(C %*% inside) + 0.1
  )
}

test_that("kkt: the same solution as the whole system of optimality conditions", {
  set.seed(1)
  p <- random_problem(40, 12)
  whole <- rbind(cbind(p$G, t(p$A)), cbind(p$A, matrix(0, 12, 12)))
  r <- absp_kkt(p$G, p$g, p$A, p$b)
  expect_identical(r$rank, 12L)
  expect_close(c(r$x, r$multipliers), solve(whole, c(p$g, p$b)), 1e-8)

  # A redundant constraint, then a contradiction.
  C <- rbind(p$A, 2 * p$A[2, ])
  again <- absp_kkt(p$G, p$g, C, c(p$b, 2 * p$b[2]))
  expect_identical(again$rank, 12L)
  expect_identical(again$multipliers[13], 0)
  expect_close(again$x, r$x, 1e-9)
  e <- error_of(absp_kkt(p$G, p$g, C, c(p$b, 2 * p$b[2] + 1)))
  expect_s3_class(e, "absp_incompatible")
  expect_null(e$result)
})

test_that("kkt: no constraints, wrong problems", {
  r <- absp_kkt(diag(c(2, 4)), c(2, 4)) # minus sign: G x = g
  expect_equal(r, list(x = c(1, 1), multipliers = numeric(), rank = 0L))
  expect_error(absp_kkt(matrix(0, 3, 3), rep(1, 3), t(c(1, 1, 1)), 1), class = "absp_singular")
  expect_error(absp_kkt(rbind(c(1, 2), c(0, 1)), c(1, 1)), "symmetric")
  expect_error(absp_kkt(matrix(1, 2, 3), c(1, 1)), "square")
  expect_error(absp_kkt(diag(2), c(1, 1), t(c(1, 1))), "together")
  expect_error(absp_kkt(diag(2), c(1, 1), t(c(1, 1, 1)), 1), "C must have 2 columns")
})

test_that("qp: optimality conditions", {
  for (seed in 1:5) {
    set.seed(seed)
    p <- random_problem()
    r <- absp_qp(p$G, p$g, p$A, p$b, p$C, p$d)
    expect_close(p$G %*% r$x + t(p$A) %*% r$y + t(p$C) %*% r$z, p$g, 1e-9)
    expect_close(p$A %*% r$x, p$b, 1e-9)
    slack <- p$d - drop(p$C %*% r$x)
    expect_gt(min(slack), -1e-9)
    expect_gte(min(r$z), 0)
    expect_lt(max(abs(slack * r$z)), 1e-8)
    expect_true(any(r$z > 0) && r$iterations > 0)
  }
  # Without inequalities it is kkt.
  equal <- absp_kkt(p$G, p$g, p$A, p$b)
  r <- absp_qp(p$G, p$g, p$A, p$b)
  expect_close(r$x, equal$x, 1e-9)
  expect_close(r$y, equal$multipliers, 1e-8)
  expect_length(r$z, 0)
})

test_that("qp: problems without solution and wrong arguments", {
  e <- error_of(absp_qp(diag(1), 0, C = rbind(1, -1), d = c(1, -3)))
  expect_s3_class(e, "absp_incompatible")
  expect_null(e$result)
  expect_error(absp_qp(diag(c(1, 0)), c(1, 1)), class = "absp_not_positive_definite")
  set.seed(7)
  p <- random_problem()
  e <- error_of(absp_qp(p$G, p$g, p$A, p$b, p$C, p$d, max_iter = 2))
  expect_s3_class(e, "absp_not_converged")
  expect_identical(e$result$iterations, 2L)
  expect_length(e$result$x, 25)

  I <- diag(2)
  expect_error(absp_qp(I, c(1, 1), C = t(c(1, 1))), "C and d")
  expect_error(absp_qp(I, c(1, 1), t(c(1, 1, 1)), 1), "A must have 2 columns")
  expect_error(absp_qp(I, c(1, 1), C = t(c(1, 1)), d = Inf), "d contains")
  expect_error(absp_qp(I, c(1, 1), tol = 0), "tol")
  expect_error(absp_qp(I, c(1, 1), max_iter = 0), "max_iter")
  expect_error(absp_qp(I, c(1, 1), dep_tol = -1), "dep_tol")
})

test_that("feasible: a point, or a proof", {
  for (seed in 1:5) {
    set.seed(seed)
    p <- random_problem()
    x <- absp_feasible(p$A, p$b, p$C, p$d)
    expect_close(p$A %*% x, p$b, 1e-9)
    expect_lt(max(p$C %*% x - p$d), 1e-8)

    # One more inequality, against a combination of the constraints: now it is impossible.
    weights <- runif(50)
    free <- rnorm(4)
    C <- rbind(p$C, -(weights %*% p$C + free %*% p$A))
    d <- c(p$d, -(sum(weights * p$d) + sum(free * p$b)) - 1)
    e <- error_of(absp_feasible(p$A, p$b, C, d))
    expect_s3_class(e, "absp_incompatible")
    expect_close(t(p$A) %*% e$result$y + t(C) %*% e$result$z, 0, 1e-9)
    expect_gte(min(e$result$z), 0)
    expect_equal(sum(p$b * e$result$y) + sum(d * e$result$z), -1)
  }
})

test_that("feasible: one kind of constraint only", {
  expect_equal(sum(absp_feasible(t(c(1, 1)), 2)), 2)
  expect_lte(sum(absp_feasible(C = t(c(1, 1)), d = -3)), -3 + 1e-9)
  e <- error_of(absp_feasible(rbind(c(1, 1), c(2, 2)), c(1, 3)))
  expect_equal(sum(e$result$y * c(1, 3)), -1)
  expect_length(e$result$z, 0)
  expect_error(absp_feasible(), "give A and b")
  expect_error(absp_feasible(b = 1), "give A and b")
  expect_error(absp_feasible(t(c(1, 1)), 2, matrix(1), 1), "C must have 2 columns")
})

# Wyndor: maximise 3 x + 5 y with x <= 4, 2 y <= 12, 3 x + 2 y <= 18.  Solution (2, 6), value 36.
wyndor <- function(...) {
  absp_lp(cbind(rbind(c(1, 0), c(0, 2), c(3, 2)), diag(3)), c(4, 12, 18), c(-3, -5, 0, 0, 0), ...)
}

test_that("lp", {
  r <- wyndor()
  expect_close(r$x, c(2, 6, 2, 0, 0), 1e-5)
  expect_equal(r$objective, -36, tolerance = 1e-6)
  expect_equal(sum(c(4, 12, 18) * r$y), -36, tolerance = 1e-6) # duality
  expect_true(r$iterations > 0 && r$iterations < 100)

  expect_close(wyndor(c(Inf, 5, Inf, Inf, Inf))$x[1:2], c(8 / 3, 5), 1e-5)
  expect_close(wyndor(5)$x[2], 5, 1e-5) # the same bound for all
  for (upper in list(0, c(1, 1, 0, 1, 1), NaN)) expect_error(wyndor(upper), "positive")
  expect_error(wyndor(c(1, 2)), "5 elements")
  expect_error(wyndor(tol = 0), "tol")
  expect_error(wyndor(max_iter = 0), "max_iter")
  expect_error(absp_lp(matrix(0, 0, 2), numeric(), c(1, 1)), "at least one")

  expect_length(error_of(wyndor(max_iter = 1))$result$x, 5)
  expect_s3_class(error_of(wyndor(max_iter = 1)), "absp_not_converged")
})

test_that("lp: the proofs that there is no solution are those of the documentation", {
  A <- rbind(c(1, 1, 1), c(1, -1, 0))
  b <- c(9, 1) # the largest sum is 2 + 1 + 3
  e <- error_of(absp_lp(A, b, c(1, 1, 1), c(2, Inf, 3)))
  expect_s3_class(e, "absp_incompatible")
  g <- drop(t(A) %*% e$result$y)
  expect_lte(g[2], 1e-9)
  expect_equal(sum(b * e$result$y) - 2 * max(g[1], 0) - 3 * max(g[3], 0), 1)
  expect_true(all(is.nan(e$result$x)) && e$result$objective == Inf)

  e <- error_of(absp_lp(t(c(1, -1, 0)), 0, c(-1, 0, 0), c(Inf, Inf, 3)))
  expect_s3_class(e, c("absp_unbounded", "absp_error", "error", "condition"), exact = TRUE)
  expect_equal(e$result$x, c(1, 1, 0))
  expect_true(is.nan(e$result$y) && e$result$objective == -Inf)
})

test_that("qp_sequence: the answers of qp, with fewer steps", {
  set.seed(11)
  p <- random_problem()
  colnames(p$G) <- paste0("x", 1:25)
  q <- absp_qp_sequence(p$G, p$A, p$C)
  steps <- c(sequence = 0, scratch = 0)
  for (i in 1:20) {
    r <- q$solve(p$g, p$b, p$d)
    s <- absp_qp(p$G, p$g, p$A, p$b, p$C, p$d)
    for (name in c("x", "y", "z")) expect_close(r[[name]], s[[name]], 1e-8)
    expect_named(r$x, colnames(p$G))
    if (i == 1) expect_identical(r$iterations, s$iterations) else steps <- steps + c(r$iterations, s$iterations)
    p$g <- p$g + 0.1 * rnorm(25)
    p$b <- p$b + 0.001 * rnorm(length(p$b))
    p$d <- p$d + 0.001 * rnorm(length(p$d))
  }
  expect_lt(steps[["sequence"]], steps[["scratch"]] / 3)
  expect_output(print(q), sprintf("25 unknowns, %d equations, %d inequalities", nrow(p$A), nrow(p$C)))
})

test_that("qp_sequence: usable after a failure, wrong arguments", {
  q <- absp_qp_sequence(diag(1), C = rbind(1, -1))
  expect_close(q$solve(5, d = c(1, 0))$x, 1, 1e-12)
  e <- error_of(q$solve(0, d = c(1, -3)))
  expect_s3_class(e, "absp_incompatible")
  expect_null(e$result)
  expect_close(q$solve(-5, d = c(1, 0))$x, 0, 1e-12)
  expect_error(q$solve(0, d = c(1, NaN)), "d contains")
  expect_error(q$solve(0), "d is required")
  expect_error(q$solve(0, 1, c(1, 0)), "b must have 0 elements")

  r <- absp_qp_sequence(diag(c(2, 4)))$solve(c(2, 4))
  expect_close(r$x, c(1, 1), 1e-14)
  expect_length(c(r$y, r$z), 0)

  set.seed(7)
  p <- random_problem()
  e <- error_of(absp_qp_sequence(p$G, p$A, p$C, max_iter = 2)$solve(p$g, p$b, p$d))
  expect_s3_class(e, "absp_not_converged")
  expect_length(e$result$x, 25)

  expect_error(absp_qp_sequence(diag(c(1, 0))), class = "absp_not_positive_definite")
  expect_error(absp_qp_sequence(diag(2), C = t(c(1, 1, 1))), "C must have 2 columns")
  expect_error(absp_qp_sequence(diag(2), tol = 0), "tol")
  expect_error(absp_qp_sequence(diag(2), max_iter = 0), "max_iter")

  # The address of the C object does not survive a copy to disk.
  file <- tempfile()
  saveRDS(q, file)
  expect_error(readRDS(file)$solve(0, d = c(1, 0)), "create it again")
})
