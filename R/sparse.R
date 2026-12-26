# Sparse matrices and iterative methods.

# The names of the methods, in the order of the library (ABSP_CG, ... in abspack.h).
krylov_methods <- c("cg", "gmres", "lsqr", "craig", "abs-cg", "abs-gmres", "abs-lsqr", "abs-craig",
                    "fridman", "bicg")

#' Sparse linear systems of any shape and rank
#'
#' Solves `A x = b` with the implicit LX algorithm, storing only the numbers different from zero. As
#' [absp_solve()], it returns a basic solution and the rank. The solution is checked in all the equations.
#'
#' The memory depends on the matrix and on the order of the equations: it is small for a band matrix, and in the
#' worst case that of a dense `n` x `n` matrix. For a large *square nonsingular* system `solve()` of the package
#' Matrix is much faster.
#'
#' @param A Matrix with `m` rows and `n` columns: any matrix of the package Matrix, or an ordinary one.
#' @param b Vector of `m` elements.
#' @param pivoting `"sparse"` saves memory, and is replaced by `"largest"` if the check of the solution fails.
#' @param dep_tol,res_tol As in [absp_solve()], but the default of `dep_tol` is `1e-10`.
#' @return A list with elements
#'   \item{x}{the solution; it takes the names of the columns of `A`}
#'   \item{rank}{numerical rank of `A`; the solution is unique only if it equals `n`}
#' @section Errors:
#' `absp_incompatible`: the equations contradict each other. `absp_not_converged`: rounding errors were too large;
#' the `result` of the error does not satisfy all the equations. See [absp_errors].
#' @seealso [absp_krylov()] for iterative methods, which need less memory.
#' @examplesIf requireNamespace("Matrix", quietly = TRUE)
#' # 3 equations in 4 unknowns
#' A <- Matrix::sparseMatrix(i = c(1, 1, 2, 3), j = c(1, 4, 2, 3), x = c(2, 1, 3, 4))
#' absp_sparse_solve(A, c(3, 3, 8))
#' @export
absp_sparse_solve <- function(A, b, pivoting = "sparse", dep_tol = NULL, res_tol = NULL) {
  A <- as_rows(A, "A")
  b <- as_real_vector(b, "b", A$m)
  answer <- .Call(
    bind_sparse_solve, A, b, as_choice(pivoting, c("sparse", "largest"), "pivoting"),
    as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol")
  )
  result <- list(x = with_names(answer$x, A$names), rank = answer$rank)
  check_status(answer, if (answer$status != 1L) result) # incompatible: x is not meaningful
  result
}

#' Least squares and minimum norm for band and staircase matrices
#'
#' For a sparse matrix whose nonzeros are close together, as in band matrices, splines and difference equations.
#' `absp_sparse_lstsq()` minimises `||A x - b||`; of all the solutions it returns the one of minimum norm.
#' `absp_sparse_minnorm()` gives the `x` of minimum norm among those with `A x = b`. Any shape and rank.
#'
#' The method is a QR factorisation by rows (for the minimum norm, of the transposed matrix), without iterations. If `w` is the
#' distance between the first and the last nonzero of a row, it needs about `m w^2` operations and `n w` numbers of
#' memory. For least squares the rows can be in any order, for the minimum norm the columns. Any pattern is accepted, but if
#' the nonzeros are far apart the cost is that of a dense matrix: then see [absp_krylov()].
#'
#' @inheritParams absp_sparse_solve
#' @param dep_tol A column (for the minimum norm, a row) is a combination of the previous ones if its new part is below
#'   `dep_tol` times its size. The default is `1e-11`.
#' @param res_tol As in [absp_solve()].
#' @return A list with elements
#'   \item{x}{the solution; it takes the names of the columns of `A`}
#'   \item{rank}{numerical rank of `A`}
#'   \item{residual}{only `absp_sparse_lstsq()`: `||A x - b||`}
#' @section Errors:
#' `absp_incompatible`: for `absp_sparse_minnorm()`, no `x` satisfies all the equations. See [absp_errors].
#' @examples
#' # A piecewise linear function with nodes 1, ..., 5 through 30 points
#' t <- seq(1, 5, length.out = 30)
#' A <- pmax(1 - abs(outer(t, 1:5, "-")), 0)
#' absp_sparse_lstsq(A, sin(t))
#'
#' # x1 + x2 = 3, x2 + x3 = 3
#' absp_sparse_minnorm(rbind(c(1, 1, 0), c(0, 1, 1)), c(3, 3))$x
#' @export
absp_sparse_lstsq <- function(A, b, dep_tol = NULL) {
  A <- as_rows(A, "A")
  b <- as_real_vector(b, "b", A$m)
  answer <- .Call(bind_sparse_lstsq, A, b, as_tolerance(dep_tol, "dep_tol"))
  check_status(answer, NULL)
  list(x = with_names(answer$x, A$names), rank = answer$rank, residual = answer$residual)
}

#' @rdname absp_sparse_lstsq
#' @export
absp_sparse_minnorm <- function(A, b, dep_tol = NULL, res_tol = NULL) {
  A <- as_rows(A, "A")
  b <- as_real_vector(b, "b", A$m)
  answer <- .Call(bind_sparse_minnorm, A, b, as_tolerance(dep_tol, "dep_tol"), as_tolerance(res_tol, "res_tol"))
  check_status(answer, NULL)
  list(x = with_names(answer$x, A$names), rank = answer$rank)
}

# The argument `restart` of the C function, which has two meanings: for "cg", "craig" and "fridman" it is the number of
# residuals ("fridman": directions) to correct against, -1 for all of them.
as_stored <- function(method, restart, reorthogonalize) {
  if (method %in% c("cg", "craig", "fridman")) {
    if (!is.null(restart)) wrong("\"%s\" has no restart", method)
    if (isTRUE(reorthogonalize)) return(-1L)
    if (isFALSE(reorthogonalize)) return(0L)
    return(as_count(reorthogonalize, "reorthogonalize"))
  }
  if (!isFALSE(reorthogonalize)) wrong("reorthogonalize is only for \"cg\", \"craig\" and \"fridman\"")
  if (is.null(restart)) return(0L)
  if (method %in% c("lsqr", "bicg")) wrong("\"%s\" has no restart", method)
  as_count(restart, "restart")
}

#' Iterative methods for linear systems
#'
#' Solves `A x = b`, or a least-squares problem, by an iterative method that starts from `x = 0`. The matrix is used
#' only to multiply vectors, and can be replaced by a function.
#'
#' | Method | Problem | Products per iteration | Vectors stored |
#' |---|---|---|---|
#' | `"cg"` | `A` symmetric positive definite | 1 | none |
#' | `"gmres"` | `A` square | 1 | 1 per iteration |
#' | `"lsqr"` | least squares, any shape | 2 | none |
#' | `"craig"` | minimum norm, any shape, compatible system | 2 | none |
#' | `"abs-cg"` | as `"cg"` | 1 | 2 per iteration |
#' | `"abs-gmres"` | as `"gmres"` | 2 | 2 per iteration |
#' | `"abs-lsqr"` | as `"lsqr"` | 3 | 2 per iteration |
#' | `"abs-craig"` | as `"craig"` | 3 or 4 | 4 per iteration |
#' | `"fridman"` | `A` symmetric, also indefinite | 1 | none |
#' | `"bicg"` | `A` square | 2 | none |
#'
#' The `abs-` methods are the others written as members of the ABS class. With exact arithmetic they would give the
#' same points; with rounding they often need fewer iterations on ill-conditioned problems, because every direction
#' is corrected against all the previous ones. `"cg"` with `reorthogonalize = TRUE` has a similar effect at a
#' lower cost.
#'
#' `"fridman"` (Fridman's method, computed in the same way as SYMMLQ) is meant for symmetric matrices with eigenvalues of both
#' signs. It reduces the error at every step; the residual may grow for a while. `"bicg"` (biconjugate gradients) can
#' stop on a division by zero: then try `"gmres"` or `"lsqr"`.
#'
#' @param A Matrix with `m` rows and `n` columns: any matrix of the package Matrix, an ordinary one, or a function
#'   that, given a vector `x` of `n` elements, returns `A x`. For the two CG and Fridman the
#'   symmetry is not checked.
#' @param b Vector of `m` elements.
#' @param method One of the names in the table.
#' @param At Only if `A` is a function: another function that, given a vector `y` of `m` elements, returns `A'y`. The
#'   methods `"cg"`, `"abs-cg"`, `"gmres"` and `"fridman"` do not need it.
#' @param n Only if `A` is a function: the number of unknowns. The default is `m`, the length of `b`.
#' @param tol Value of `residual` at which the iteration stops. `"lsqr"` also stops when
#'   `||b - A x|| <= tol ||b||`.
#' @param max_iter Largest number of iterations. The default, `NULL`, is `2 n`, and `2 max(m, n)` for the two Craig.
#' @param restart For `"gmres"` and the `abs-` methods: iterations after which the stored vectors are forgotten. It
#'   limits the memory, and may slow down or prevent convergence. The default, `NULL`, is never.
#' @param reorthogonalize For `"cg"` and `"craig"`: `TRUE` corrects each residual against all the previous ones, a
#'   number only against that many. For `"fridman"`: the same for the directions.
#' @return A list with elements
#'   \item{x}{the solution; it takes the names of the columns of `A`}
#'   \item{iterations}{iterations performed}
#'   \item{residual}{`||b - A x|| / ||b||`, or `||A'(b - A x)|| / ||A'b||` for the two LSQR, computed from `x`}
#'   \item{history}{the same quantity as seen by the method, at the start and after each iteration}
#' @section Errors:
#' `absp_not_converged`: the `result` of the error is the last point, or the best one for the `abs-` methods, Fridman and BiCG. The residual is
#' computed again from `x` before declaring success. `absp_not_positive_definite`: `"cg"` found that the matrix is
#' not positive definite. See [absp_errors]. An error raised by the functions `A` and `At` reaches the caller
#' unchanged.
#' @examples
#' absp_krylov(rbind(c(4, 1), c(1, 3)), c(5, 4), "cg")
#'
#' # -x[i-1] + 2.5 x[i] - x[i+1] = b[i], without storing the matrix
#' A <- function(x) 2.5 * x - c(0, x[-length(x)]) - c(x[-1], 0)
#' r <- absp_krylov(A, b = rep(1, 1000), "cg")
#' r$iterations
#' max(abs(A(r$x) - 1))
#' @export
absp_krylov <- function(A, b, method, At = NULL, n = NULL, tol = 1e-8, max_iter = NULL, restart = NULL,
                        reorthogonalize = FALSE) {
  number <- as_choice(method, krylov_methods, "method")
  if (is.function(A)) {
    b <- as_real_vector(b, "b", length(b))
    size <- c(length(b), if (is.null(n)) length(b) else as_count(n, "n"))
    if (is.null(At)) {
      if (!method %in% c("cg", "abs-cg", "gmres", "fridman")) wrong("\"%s\" also needs At, the product with the transposed matrix", method)
    } else if (!is.function(At)) {
      wrong("At must be a function")
    }
    product <- A
    operator <- function(x, transposed) {
      if (transposed) as_real_vector(At(x), "the result of At", size[2]) else as_real_vector(product(x), "the result of A", size[1])
    }
    unknowns <- NULL
  } else {
    if (!is.null(At) || !is.null(n)) wrong("At and n are only for a function A")
    operator <- as_rows(A, "A")
    size <- c(operator$m, operator$n)
    unknowns <- operator$names
    b <- as_real_vector(b, "b", size[1])
  }
  if (min(size) == 0L) wrong("A must have at least one row and one column")
  if (size[1] != size[2] && method %in% c("cg", "abs-cg", "gmres", "abs-gmres", "fridman", "bicg")) {
    wrong("\"%s\" needs a square matrix, not %d x %d", method, size[1], size[2])
  }
  # The default of the library, needed here to know the size of the history.
  steps <- if (is.null(max_iter)) {
    as.integer(min(2 * (if (grepl("craig", method)) max(size) else size[2]), .Machine$integer.max - 1))
  } else {
    as_limit(max_iter)
  }
  given <- is.function(operator)
  answer <- .Call(
    bind_krylov, number, operator, if (given) size[1], if (given) size[2], b, as_positive(tol), steps,
    as_stored(method, restart, reorthogonalize)
  )
  result <- list(
    x = with_names(answer$x, unknowns), iterations = answer$iterations, residual = answer$residual,
    history = answer$history[seq_len(answer$iterations + 1L)]
  )
  check_status(answer, result)
  result
}

#' Sparse quadratic programming with few equality constraints
#'
#' Minimises `1/2 x'G x - g'x` subject to `C x = c`, for many unknowns and **few** constraints. Note the **minus** sign
#' before `g`, as in [absp_kkt()]. The method is the conjugate gradient one, preconditioned by an incomplete Cholesky
#' factorization of `G` when there is one, and projected on the constraints by Huang's method. Besides the matrices it
#' stores about `k n` numbers, for `k` constraints, and as many as the nonzeros of `G`.
#'
#' @param G Matrix `n` x `n`, symmetric and positive definite on the null space of `C`: any matrix of the package
#'   Matrix, or an ordinary one.
#' @param g Vector of `n` elements.
#' @param C,c The constraints: a matrix with `k` rows and `n` columns, sparse or not, and a vector of `k` elements. Give
#'   both or neither. They may be redundant.
#' @param tol Projected residual at which the iteration stops, relative to the projections of `g` and of `G x` at the
#'   starting point.
#' @param dep_tol As in [absp_solve()], for the constraints. The default, `NULL`, is `1e-10`.
#' @param max_iter Largest number of iterations. The default, `NULL`, is `n`.
#' @return A list with elements
#'   \item{x}{the minimiser}
#'   \item{multipliers}{Lagrange multipliers, one per constraint: `G x + C' multipliers = g`}
#'   \item{rank}{number of independent constraints}
#'   \item{iterations}{iterations of the conjugate gradients}
#' @section Errors:
#' `absp_incompatible`: the constraints contradict each other. `absp_not_positive_definite`: `G` is not positive
#' definite on the null space of `C`. `absp_not_converged`: the `result` of the error is the last point, which
#' satisfies the constraints. See [absp_errors].
#' @examplesIf requireNamespace("Matrix", quietly = TRUE)
#' # 1000 unknowns whose sum is 1
#' n <- 1000
#' G <- Matrix::bandSparse(n, k = 0:1, diagonals = list(rep(2.5, n), rep(-1, n - 1)), symmetric = TRUE)
#' r <- absp_sparse_kkt(G, rep(0, n), C = matrix(1, 1, n), c = 1)
#' sum(r$x)
#' r$iterations
#' @export
absp_sparse_kkt <- function(G, g, C = NULL, c = NULL, tol = 1e-10, dep_tol = NULL, max_iter = NULL) {
  G <- as_rows(G, "G")
  n <- G$n
  if (G$m != n || n == 0L) wrong("G must be square and not empty, not %d x %d", G$m, n)
  g <- as_real_vector(g, "g", n)
  if (is.null(C) != is.null(c)) wrong("C and c must be given together")
  C <- as_rows(if (is.null(C)) matrix(0, 0, n) else C, "C")
  if (C$n != n) wrong("C must have %d columns, not %d", n, C$n)
  c <- as_real_vector(if (is.null(c)) numeric() else c, "c", C$m)
  answer <- .Call(
    bind_sparse_kkt, G, g, C, c, as_positive(tol), as_tolerance(dep_tol, "dep_tol"), as_limit(max_iter)
  )
  if (answer$status == -5L) wrong("G must be symmetric")
  result <- list(
    x = with_names(answer$x, G$names), multipliers = answer$multipliers, rank = answer$rank,
    iterations = answer$iterations
  )
  check_status(answer, if (answer$status == 3L) result)
  result
}

#' Quasi-Newton update of a sparse matrix
#'
#' Finds the matrix `B1` close to `B`, with the same pattern, that satisfies `B1 d = y`. In a quasi-Newton method `d` is the step
#' and `y` the change of the gradient, or of the values of the equations.
#'
#' | Method | Matrix |
#' |---|---|
#' | `"explicit"` | symmetric; one row after the other with an explicit formula (Spedicato and Zhao 1993) |
#' | `"least_change"` | symmetric; the nearest to `B` (Marwil, Toint), with twice the work |
#' | `"general"` | not symmetric, any shape (Schubert) |
#' | `"definite"` | symmetric positive definite; `"explicit"` followed by a correction if needed |
#'
#' @param B Matrix with `m` rows and `n` columns, of the package Matrix or an ordinary one. In a sparse matrix of the package
#'   Matrix the elements stored may change, **zeros included**, and the others stay zero. In an ordinary matrix the elements
#'   different from zero may change.
#' @param d Vector of `n` elements.
#' @param y Vector of `m` elements.
#' @param method See the table.
#' @param fixed Matrix of the size of `B`, `TRUE` or different from zero where the element of `B` must not change.
#'   Symmetric for the symmetric methods. `NULL`: all of them may change.
#' @return The matrix `B1`: of class `dgCMatrix` if `B` is of the package Matrix, otherwise an ordinary one.
#' @section Errors:
#' `absp_incompatible`: some rows cannot satisfy the equation, because `d` is zero at all their elements that may change; the
#' `result` of the error satisfies it in the other rows. `absp_not_positive_definite`: no definite matrix was found, and there is
#' none if `sum(d * y) <= 0`; the `result` is that of `"explicit"`. See [absp_errors].
#' @references
#' Spedicato, E., Zhao, J. (1993). Explicit general solution of the quasi-Newton equation with sparsity and symmetry.
#' *Optimization Methods and Software* 2, 311-319.
#' @seealso [absp_sparse_minimize()], which uses these updates.
#' @examples
#' B <- rbind(c(2, 1, 0), c(1, 2, 1), c(0, 1, 2))
#' B1 <- absp_sparse_secant(B, c(1, 0, 0), c(3, 2, 0))
#' B1
#' B1 %*% c(1, 0, 0)
#' @export
absp_sparse_secant <- function(B, d, y, method = "explicit", fixed = NULL) {
  code <- as_choice(method, c("explicit", "least_change", "general", "definite"), "method")
  rows <- as_rows(B, "B")
  d <- as_real_vector(d, "d", rows$n)
  y <- as_real_vector(y, "y", rows$m)
  row_of <- function(s) rep.int(seq_len(s$m), diff(s$row_ptr))
  if (!is.null(fixed)) {
    marks <- as_rows(fixed, "fixed")
    if (marks$m != rows$m || marks$n != rows$n) {
      wrong("fixed must have the size of B, %d x %d, not %d x %d", rows$m, rows$n, marks$m, marks$n)
    }
    # Each element is identified by one number, a double because it may be large.
    place <- function(s) (row_of(s) - 1) * s$n + s$col
    fixed <- as.integer(place(rows) %in% place(marks)[marks$val != 0])
  }
  answer <- .Call(bind_sparse_secant, code, rows, fixed, d, y)
  if (answer$status == 1L) {
    answer$message <- sprintf(
      "row %d cannot satisfy the equation: d is zero at all its elements that may change", answer$failed + 1L
    )
  }
  if (isS4(B)) {
    result <- methods::new("dgRMatrix", p = rows$row_ptr, j = rows$col, x = answer$val, Dim = dim(B), Dimnames = dimnames(B))
    result <- as(result, "CsparseMatrix")
  } else {
    result <- matrix(0, rows$m, rows$n, dimnames = dimnames(B))
    result[cbind(row_of(rows), rows$col + 1L)] <- answer$val
  }
  check_status(answer, result)
  result
}
