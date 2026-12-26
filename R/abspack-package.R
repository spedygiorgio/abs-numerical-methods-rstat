#' ABSPACK 2 for R: the ABS (Abaffy-Broyden-Spedicato) methods
#'
#' | Function | Problem |
#' |---|---|
#' | [absp_solve()] | `A x = b` for a matrix of any shape and rank |
#' | [absp_minnorm()] | the same, choosing the solution of minimum norm |
#' | [absp_lstsq()] | least squares |
#' | [absp_lstsq_refined()] | the same, or a square system, correct to about 15 digits |
#' | [absp_nullspace()] | basis of the null space |
#' | [absp_rank()] | numerical rank |
#' | [absp_kkt()] | quadratic programming with equality constraints |
#' | [absp_qp()] | quadratic programming with equations and inequalities |
#' | [absp_feasible()] | a point that satisfies equations and inequalities, or a proof that none exists |
#' | [absp_lp()] | linear programming |
#' | [absp_stochastic()] | the law of the solution of a system with a random right-hand side |
#' | [absp_sparse_solve()] | `A x = b` for a sparse matrix of any shape and rank |
#' | [absp_sparse_lstsq()], [absp_sparse_minnorm()] | least squares and minimum norm for band and staircase matrices |
#' | [absp_banded_solve()], [absp_banded_rows()] | `A x = b` for a band matrix, also with full rows and columns at the end |
#' | [absp_krylov()] | iterative methods: CG, GMRES, LSQR, Craig and their ABS forms |
#' | [absp_sparse_kkt()] | sparse quadratic programming with few equality constraints |
#' | [absp_minimize()] | minimum of a smooth function under linear constraints |
#' | [absp_sparse_minimize()] | minimum of a function of many unknowns whose Hessian is sparse |
#' | [absp_sparse_secant()] | quasi-Newton update of a sparse matrix |
#' | [absp_nonlinear()] | systems of nonlinear equations |
#' | [absp_nonlinear_lstsq()] | nonlinear least squares |
#' | [absp_isolve()] | all the integer solutions of `A x = b`, exact |
#' | [absp_hermite()] | Hermite normal form of an integer matrix, exact |
#' | [absp_iinequalities()] | all the integer solutions of `A x <= b`, exact, for independent rows |
#' | [absp_ilp()] | integer linear programming, exact, for independent rows |
#' | [absp_stream()] | equations that arrive one at a time, and can be removed or changed |
#'
#' The names are those of the Python package `abspack`, with the prefix `absp_` of the C library: without it,
#' `solve` and `rank` would hide the functions of base R.
#'
#' The results are lists. A problem without a solution gives an error that can be recognised by its class, see
#' [absp_errors]. The examples of `vignette("abspack")` show how the functions are used together.
#'
#' @references
#' Abaffy, J., Broyden, C. G., Spedicato, E. (1984). A class of direct methods for linear systems.
#' *Numerische Mathematik* 45, 361-376. \doi{10.1007/BF01391414}
#'
#' @useDynLib abspack, .registration = TRUE
#' @importFrom methods as
#' @keywords internal
"_PACKAGE"

#' Version of the compiled library
#'
#' @return A list with two texts: `version`, and `blas`, that is, what performs the matrix products. In this
#'   package they are done by the BLAS that R itself uses (`"external BLAS"`): see [extSoftVersion()] and, for
#'   a faster one, the manual "R Installation and Administration".
#' @examples
#' absp_library_info()
#' @export
absp_library_info <- function() {
  info <- .Call(bind_info)
  v <- info[[1]] # 10000 * major + 100 * minor + patch
  list(version = paste(v %/% 10000L, v %/% 100L %% 100L, v %% 100L, sep = "."), blas = info[[2]])
}
