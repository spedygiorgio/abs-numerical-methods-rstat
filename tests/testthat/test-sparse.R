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

methods_of_krylov <- c("cg", "gmres", "lsqr", "craig", "abs-cg", "abs-gmres", "abs-lsqr", "abs-craig")

test_that("iterative methods, with a matrix and with functions", {
  set.seed(3)
  x <- rnorm(80)
  for (method in methods_of_krylov) {
    A <- tridiagonal(80, if (grepl("cg", method)) 0 else 0.4)
    b <- drop(A %*% x)
    r <- absp_krylov(A, b, method, tol = 1e-12)
    expect_close(r$x, x, 1e-10)
    expect_lte(r$residual, 1e-11)
    expect_length(r$history, r$iterations + 1)
    expect_equal(r$history[1], 1)

    needs_At <- !method %in% c("cg", "abs-cg", "gmres")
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

test_that("reorthogonalisation saves iterations on an ill-conditioned matrix", {
  A <- diag(10^seq(-6, 0, length.out = 60))
  b <- rep(1, 60)
  plain <- absp_krylov(A, b, "cg", max_iter = 5000)$iterations
  expect_gt(plain, 60)
  expect_lte(absp_krylov(A, b, "cg", max_iter = 5000, reorthogonalize = TRUE)$iterations, 60)
  expect_lte(absp_krylov(A, b, "abs-cg", max_iter = 5000)$iterations, 61)
  expect_lte(absp_krylov(A, b, "cg", max_iter = 5000, reorthogonalize = 10)$residual, 1e-7)
})

test_that("iterative methods: errors", {
  A <- tridiagonal(50)
  b <- rep(1:2, 25)
  e <- error_of(absp_krylov(A, b, "cg", max_iter = 3))
  expect_s3_class(e, "absp_not_converged")
  expect_identical(e$result$iterations, 3L)
  expect_error(absp_krylov(diag(c(1, -1)), c(1, 1), "cg"), class = "absp_not_positive_definite")
  expect_error(absp_krylov(A, b, "bicg"), "method must be one of")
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
