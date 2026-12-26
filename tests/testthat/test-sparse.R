# Sparse matrices and iterative methods, compared with base R and with the dense functions.

tridiagonal <- function(n, skew = 0) {
  A <- diag(2.5, n)
  A[cbind(2:n, 1:(n - 1))] <- -1 - skew
  A[cbind(1:(n - 1), 2:n)] <- -1 + skew
  A
}

sparse_normal <- function(m, n, density) normal(m, n) * (runif(m * n) < density)

test_that("sparse systems, every shape and rank", {
  set.seed(1)
  for (s in list(c(30, 50), c(50, 30), c(40, 40), c(1, 5), c(5, 1))) {
    for (pivoting in c("sparse", "largest")) {
      for (i in 1:10) {
        A <- sparse_normal(s[1], s[2], 0.05)
        b <- drop(A %*% rnorm(s[2]))
        r <- absp_sparse_solve(A, b, pivoting)
        expect_identical(r$rank, sum(svd(A)$d > 1e-9))
        expect_close(A %*% r$x, b, 1e-9)
      }
    }
  }
})

test_that("the matrices of the package Matrix", {
  skip_if_not_installed("Matrix")
  set.seed(2)
  x <- rnorm(60)
  A <- tridiagonal(60, 0.3)
  S <- tridiagonal(60)
  U <- S * upper.tri(S, diag = TRUE)
  C <- methods::as(A, "CsparseMatrix")
  T <- Matrix::sparseMatrix(i = c(1, 1, 2), j = c(1, 1, 2), x = c(1, 2, 4), repr = "T") # a repeated entry
  cases <- list(
    list(C, A),
    list(methods::as(C, "TsparseMatrix"), A),
    list(methods::as(C, "RsparseMatrix"), A),
    list(Matrix::Matrix(A, sparse = FALSE), A),
    list(Matrix::forceSymmetric(methods::as(S, "CsparseMatrix")), S), # only half of it is stored
    list(Matrix::triu(methods::as(U, "CsparseMatrix")), U),
    list(Matrix::Diagonal(60), diag(60)), # no numbers stored
    list(Matrix::Diagonal(60, 1:60), diag(1:60)),
    list(T, diag(c(3, 4))),
    list(Matrix::sparseMatrix(i = 1:3, j = 3:1), diag(3)[3:1, ]) # only positions, without numbers
  )
  for (case in cases) {
    known <- x[seq_len(ncol(case[[2]]))]
    r <- absp_sparse_solve(case[[1]], case[[2]] %*% known)
    expect_identical(r$rank, length(known))
    expect_close(r$x, known, 1e-10)
  }
  named <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = 1:2, dimnames = list(NULL, c("p", "q")))
  expect_equal(absp_sparse_solve(named, c(1, 4))$x, c(p = 1, q = 2))
  expect_identical(absp_sparse_solve(Matrix::sparseMatrix(i = integer(), j = integer(), x = numeric(), dims = 2:3), c(0, 0)),
                   list(x = numeric(3), rank = 0L))
})

test_that("sparse systems: names, empty matrices and errors", {
  expect_equal(absp_sparse_solve(cbind(p = c(2, 0), q = c(0, 4)), c(2, 8))$x, c(p = 1, q = 2))
  for (s in list(c(0, 0), c(0, 3), c(3, 0))) {
    expect_identical(absp_sparse_solve(matrix(0, s[1], s[2]), numeric(s[1])), list(x = numeric(s[2]), rank = 0L))
  }
  e <- error_of(absp_sparse_solve(rbind(c(1, 1), c(2, 2)), c(1, 3)))
  expect_s3_class(e, "absp_incompatible")
  expect_null(e$result)
  expect_error(absp_sparse_solve(diag(2), 1:3), "b must have 2 elements")
  expect_error(absp_sparse_solve(diag(2), 1:2, pivoting = "none"), "pivoting must be one of \"sparse\", \"largest\"")
  expect_error(absp_sparse_solve(matrix(NaN), 1), "A contains NA")
})

methods_of_krylov <- c("cg", "gmres", "lsqr", "craig", "abs-cg", "abs-gmres", "abs-lsqr", "abs-craig",
                       "fridman", "bicg")

test_that("iterative methods, with a matrix and with functions", {
  set.seed(3)
  x <- rnorm(80)
  for (method in methods_of_krylov) {
    A <- tridiagonal(80, if (method %in% c("cg", "abs-cg", "fridman")) 0 else 0.4)
    b <- drop(A %*% x)
    r <- absp_krylov(A, b, method, tol = 1e-12)
    expect_close(r$x, x, 1e-10)
    expect_lte(r$residual, 1e-11)
    expect_length(r$history, r$iterations + 1)
    expect_equal(r$history[1], 1)

    needs_At <- !method %in% c("cg", "abs-cg", "gmres", "fridman")
    forward <- function(x) A %*% x # a matrix with one column is accepted
    if (needs_At) expect_error(absp_krylov(forward, b, method), "also needs At")
    same <- absp_krylov(forward, b, method, At = if (needs_At) function(y) crossprod(A, y), tol = 1e-12)
    expect_close(same$x, r$x, 1e-11)
  }
})

test_that("least squares and minimum norm", {
  set.seed(4)
  A <- normal(60, 20)
  b <- rnorm(60)
  for (method in c("lsqr", "abs-lsqr")) {
    expect_close(absp_krylov(A, b, method, tol = 1e-12)$x, pseudoinverse(A) %*% b, 1e-10)
    r <- absp_krylov(function(x) A %*% x, b, method, At = function(y) t(A) %*% y, n = 20, tol = 1e-12)
    expect_close(r$x, pseudoinverse(A) %*% b, 1e-10)
  }
  for (method in c("craig", "abs-craig")) {
    expect_close(absp_krylov(t(A), b[1:20], method, tol = 1e-12)$x, pseudoinverse(t(A)) %*% b[1:20], 1e-10)
  }
})

test_that("ABS Craig reaches the tolerance on an ill-conditioned matrix", {
  # Singular values from 1 to 1e-8.
  set.seed(1)
  U <- qr.Q(qr(matrix(rnorm(60 * 60), 60)))
  V <- qr.Q(qr(matrix(rnorm(90 * 60), 90)))
  A <- U %*% (10^seq(0, -8, length.out = 60) * t(V))
  r <- absp_krylov(A, A %*% (V %*% rnorm(60)), "abs-craig", tol = 1e-12)
  expect_lte(r$residual, 1e-11)
  expect_lt(r$iterations, 120)
})

test_that("reorthogonalisation saves iterations on an ill-conditioned matrix", {
  A <- diag(10^seq(-6, 0, length.out = 60))
  b <- rep(1, 60)
  plain <- absp_krylov(A, b, "cg", max_iter = 5000)$iterations
  expect_gt(plain, 60)
  expect_lte(absp_krylov(A, b, "cg", max_iter = 5000, reorthogonalize = TRUE)$iterations, 60)
  expect_lte(absp_krylov(A, b, "abs-cg", max_iter = 5000)$iterations, 61)
  expect_lte(absp_krylov(A, b, "cg", max_iter = 5000, reorthogonalize = 10)$residual, 1e-7)
})

test_that("symmetric indefinite matrix", {
  set.seed(5)
  d <- 10^seq(-2, 0, length.out = 80) * c(1, -1)
  Q <- qr.Q(qr(normal(80, 80)))
  A <- Q %*% (d * t(Q))
  A <- (A + t(A)) / 2
  x <- rnorm(80)
  b <- drop(A %*% x)
  expect_error(absp_krylov(A, b, "cg", max_iter = 3000), class = "absp_not_positive_definite")
  plain <- absp_krylov(A, b, "fridman", tol = 1e-11, max_iter = 3000)
  full <- absp_krylov(A, b, "fridman", tol = 1e-11, max_iter = 3000, reorthogonalize = TRUE)
  expect_close(plain$x, x, 1e-8)
  expect_close(full$x, x, 1e-8)
  expect_gt(plain$iterations, 81)
  expect_lte(full$iterations, 81)
})

test_that("iterative methods: errors", {
  A <- tridiagonal(50)
  b <- rep(1:2, 25)
  e <- error_of(absp_krylov(A, b, "cg", max_iter = 3))
  expect_s3_class(e, "absp_not_converged")
  expect_identical(e$result$iterations, 3L)
  expect_error(absp_krylov(diag(c(1, -1)), c(1, 1), "cg"), class = "absp_not_positive_definite")
  expect_error(absp_krylov(A, b, "minres"), "method must be one of")
  expect_error(absp_krylov(A, b, "bicg", restart = 3), "no restart")
  expect_error(absp_krylov(A, b, "fridman", restart = 3), "no restart")
  expect_error(absp_krylov(rbind(c(0, 1), c(-1, 0)), c(1, 0), "bicg"), "breakdown")
  expect_error(absp_krylov(A, b, "cg", restart = 3), "no restart")
  expect_error(absp_krylov(A, b, "lsqr", restart = 3), "no restart")
  expect_error(absp_krylov(A, b, "gmres", reorthogonalize = TRUE), "only for")
  expect_error(absp_krylov(A, b, "cg", tol = 0), "positive")
  expect_error(absp_krylov(A, b, "cg", n = 50), "only for a function")
  expect_error(absp_krylov(matrix(1, 2, 3), c(1, 1), "gmres"), "square matrix, not 2 x 3")
  expect_error(absp_krylov(function(x) x[1:2], c(1, 1, 1), "cg"), "the result of A must have 3 elements, not 2")
  expect_error(absp_krylov(function(x) x * NA, c(1, 1, 1), "cg"), "the result of A contains NA")
})

test_that("sparse quadratic programming", {
  set.seed(5)
  n <- 120
  G <- tridiagonal(n)
  C <- sparse_normal(6, n, 0.2)
  g <- rnorm(n)
  c <- rnorm(6)
  expected <- absp_kkt(G, g, C, c)
  r <- absp_sparse_kkt(G, g, C, c, tol = 1e-12)
  expect_close(r$x, expected$x, 1e-9)
  expect_close(r$multipliers, expected$multipliers, 1e-8)
  expect_identical(r$rank, 6L)
  free <- absp_sparse_kkt(G, g)
  expect_close(G %*% free$x, g, 1e-8)
  expect_length(free$multipliers, 0)
  if (requireNamespace("Matrix", quietly = TRUE)) {
    same <- absp_sparse_kkt(Matrix::Matrix(G, sparse = TRUE), g, Matrix::Matrix(C, sparse = TRUE), c, tol = 1e-12)
    expect_equal(same$x, r$x)
  }

  I <- diag(3)
  expect_error(absp_sparse_kkt(I, rep(0, 3), rbind(rep(1, 3), rep(1, 3)), 1:2), class = "absp_incompatible")
  expect_error(absp_sparse_kkt(-I, 1:3), class = "absp_not_positive_definite")
  expect_error(absp_sparse_kkt(rbind(1:2, 0:1), 1:2), "symmetric")
  expect_error(absp_sparse_kkt(I, 1:3, C = rbind(1:3)), "together")
  expect_error(absp_sparse_kkt(I, 1:3, rbind(1:2), 1), "3 columns")
})

test_that("quasi-Newton update, four methods", {
  set.seed(5)
  B <- tridiagonal(50)
  d <- rnorm(50)
  d[seq(1, 50, 7)] <- 0
  y <- drop((B + diag(runif(50))) %*% d)
  for (method in c("explicit", "least_change", "definite", "general")) {
    new <- absp_sparse_secant(B, d, y, method)
    expect_close(new %*% d, y, 1e-12)
    expect_true(all(new[B == 0] == 0))
    if (method != "general") expect_identical(new, t(new))
    if (method == "definite") expect_gt(min(eigen(new, TRUE)$values), 0)
    skip_if_not_installed("Matrix")
    for (S in list(Matrix::Matrix(B, sparse = TRUE), as(Matrix::Matrix(B, sparse = TRUE), "generalMatrix"))) {
      sparse <- absp_sparse_secant(S, d, y, method)
      expect_s4_class(sparse, "dgCMatrix")
      expect_identical(unname(as.matrix(sparse)), new)
    }
  }
})

test_that("least-change update, against a constrained problem in the upper triangle", {
  set.seed(6)
  n <- 6
  B <- tridiagonal(n)
  d <- rnorm(n)
  y <- rnorm(n)
  upper <- rbind(cbind(1:n, 1:n), cbind(1:(n - 1), 2:n))
  equations <- matrix(0, n, nrow(upper))
  for (k in seq_len(nrow(upper))) {
    equations[upper[k, 1], k] <- d[upper[k, 2]]
    equations[upper[k, 2], k] <- d[upper[k, 1]]
  }
  weights <- diag(ifelse(upper[, 1] == upper[, 2], 1, 2))
  change <- absp_kkt(weights, numeric(nrow(upper)), equations, drop(y - B %*% d))$x
  expect_close((absp_sparse_secant(B, d, y, "least_change") - B)[upper], change, 1e-10)
})

test_that("quasi-Newton update: rectangular matrix, names, fixed elements, stored zeros", {
  set.seed(7)
  B <- sparse_normal(20, 30, 0.4)
  colnames(B) <- paste0("x", 1:30)
  d <- rnorm(30)
  y <- rnorm(20)
  new <- absp_sparse_secant(B, d, y, "general")
  expect_close(new %*% d, y, 1e-12)
  expect_identical(colnames(new), colnames(B))

  skip_if_not_installed("Matrix")
  # (1, 2) and (2, 1) are stored zeros.
  B <- Matrix::sparseMatrix(i = c(1, 1, 2, 2, 2, 3, 3), j = c(1, 2, 2, 1, 3, 2, 3), x = c(1, 0, 1, 0, 2, 2, 1))
  d <- c(1, 0, -2)
  y <- c(1, 1, -1)
  new <- absp_sparse_secant(B, d, y)
  expect_length(new@x, 7)
  expect_false(new[2, 1] == 0)
  fixed <- matrix(FALSE, 3, 3)
  fixed[1, 2] <- fixed[2, 1] <- TRUE
  for (f in list(fixed, fixed + 0, Matrix::Matrix(fixed, sparse = TRUE))) {
    new <- absp_sparse_secant(B, d, y, fixed = f)
    expect_true(new[1, 2] == 0 && new[2, 1] == 0)
    expect_close(as.matrix(new) %*% d, y, 1e-14)
  }
  # Elements given twice are added.
  twice <- methods::new("dgTMatrix", i = c(0L, 0L, 1L), j = c(0L, 0L, 1L), x = c(1, 2, 4), Dim = c(2L, 2L))
  expect_equal(unname(as.matrix(absp_sparse_secant(twice, c(1, 1), c(5, 4)))), diag(c(5, 4)))
})

test_that("quasi-Newton update: errors", {
  e <- error_of(absp_sparse_secant(diag(2), c(1, 0), c(3, 1)))
  expect_s3_class(e, "absp_incompatible")
  expect_match(conditionMessage(e), "row 2 ")
  expect_equal(e$result[1, 1], 3)
  e <- error_of(absp_sparse_secant(diag(2), c(1, 1), c(1, -3), "definite"))
  expect_s3_class(e, "absp_not_positive_definite")
  expect_equal(e$result, diag(c(1, -3)))
  expect_error(absp_sparse_secant(rbind(1:2, 3:4), c(1, 1), c(1, 1)), "symmetric")
  expect_error(absp_sparse_secant(t(1:2), c(1, 1), 1), "square")
  expect_error(absp_sparse_secant(diag(2), c(1, 1), c(1, 1), "bfgs"), "method must be one of")
  expect_error(absp_sparse_secant(diag(2), c(1, 1), c(1, 1), fixed = matrix(1)), "size of B")
  expect_error(absp_sparse_secant(diag(2), 1, c(1, 1)), "d must have 2 elements")
})

engval <- function(x) {
  n <- length(x)
  t <- x[-n]^2 + x[-1]^2
  sum(t^2 - 4 * x[-n] + 3)
}
engval_gradient <- function(x) {
  n <- length(x)
  t <- x[-n]^2 + x[-1]^2
  c(4 * t * x[-n] - 4, 0) + c(0, 4 * t * x[-1])
}

test_that("minimum of a function with a sparse Hessian", {
  n <- 200
  x0 <- rep(2, n)
  names(x0) <- paste0("x", 1:n)
  pattern <- abs(outer(1:n, 1:n, "-")) == 1 # without the diagonal
  for (method in c("explicit", "least_change", "differences")) {
    calls <- 0
    counted <- function(x) {
      calls <<- calls + 1
      engval(x)
    }
    r <- absp_sparse_minimize(counted, x0, engval_gradient, pattern, method)
    expect_equal(r$evaluations, calls)
    expect_identical(r$value, engval(r$x))
    expect_named(r$x, names(x0))
    expect_identical(unname(r$gradient), unname(engval_gradient(r$x)))
    expect_lte(max(abs(r$gradient)), 1e-7 * max(abs(engval_gradient(x0))))
    if (requireNamespace("Matrix", quietly = TRUE)) {
      sparse <- Matrix::bandSparse(n, k = c(-1, 1)) # a pattern without values
      expect_identical(absp_sparse_minimize(engval, x0, engval_gradient, sparse, method)$x, r$x)
    }
  }
})

test_that("minimum with a sparse Hessian: errors", {
  x0 <- rep(2, 20)
  pattern <- abs(outer(1:20, 1:20, "-")) <= 1
  e <- error_of(absp_sparse_minimize(engval, x0, engval_gradient, pattern, max_iter = 2))
  expect_s3_class(e, "absp_not_converged")
  expect_match(conditionMessage(e), "max_iter")
  expect_lt(e$result$value, engval(x0))
  # No minimum.
  expect_error(absp_sparse_minimize(sum, x0, function(x) 0 * x + 1, pattern), class = "absp_not_converged")
  broken <- function(x) stop("mine")
  expect_error(absp_sparse_minimize(broken, x0, engval_gradient, pattern), "mine")
  expect_error(absp_sparse_minimize(engval, x0, broken, pattern), "mine")
  expect_error(absp_sparse_minimize(engval, x0, engval_gradient, diag(3)), "20 rows and columns")
  expect_error(absp_sparse_minimize(engval, x0, engval_gradient, upper.tri(diag(20))), "symmetric")
  expect_error(absp_sparse_minimize(engval, x0, engval_gradient, pattern, "definite"), "method must be one of")
  undefined <- function(x) if (all(x > 0)) sum(x - log(x)) else NaN
  slope <- function(x) {
    stopifnot(x > 0)
    1 - 1 / x
  }
  expect_close(absp_sparse_minimize(undefined, rep(10, 20), slope, pattern)$x, 1, 1e-6)
})
