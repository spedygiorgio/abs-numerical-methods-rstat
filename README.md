# abspack

The **ABS (Abaffy-Broyden-Spedicato) methods** for R: linear systems of any shape and rank, least squares, null spaces,
sparse and iterative methods, nonlinear equations and optimisation, quadratic and linear programming, linear inequalities, integer systems,
and systems whose equations arrive one at a time and can change. The package contains the compiled library ABSPACK 2, calls it through its C interface, and depends on no
other package.

```r
library(abspack)

absp_solve(rbind(c(2, 1), c(1, -1)), c(5, 1))       # x = (2, 1), rank = 2

# One equation in three unknowns: not an error, the rank tells that the solution is not unique
A <- rbind(c(1, 1, 1))
absp_solve(A, 3)$x                                  # (3, 0, 0), a basic solution
absp_minnorm(A, 3)$x                                # (1, 1, 1), the shortest solution
absp_nullspace(A)                                   # the directions in which x can move

# Equations that arrive one at a time
s <- absp_stream(3, "minnorm")
s$add(c(1, 1, 1), 3)                                # TRUE: a new equation
s$add(c(2, 2, 2), 6)                                # FALSE: already implied
s$x                                                 # (1, 1, 1)

# The point nearest to (2, 1) with x + y <= 1
absp_qp(diag(2), c(2, 1), C = rbind(c(1, 1)), d = 1)$x   # (1, 0)

# All the integer solutions of 6 x + 10 y = 4
absp_isolve(rbind(c(6, 10)), 4)                     # x + nullspace %*% q for every integer q

# Nonlinear equations: x^2 + y^2 = 5, x y = 2, starting from (3, 0.5)
absp_nonlinear(function(x) c(x[1]^2 + x[2]^2 - 5, x[1] * x[2] - 2), c(3, 0.5))$x    # (2, 1)
```

The vignette, `vignette("abspack")`, is a tour by examples: a water network with meters, a portfolio, the angles of a
triangle, a chemical reaction. Its source is [vignettes/abspack.Rmd](vignettes/abspack.Rmd).

## Installation

The package is not on CRAN. It needs R 4.1 or later and a C++17 compiler (on Windows
[Rtools](https://cran.r-project.org/bin/windows/Rtools/), on macOS the command line tools of Xcode):

```r
# install.packages("remotes")
remotes::install_github("spedygiorgio/abs-numerical-methods-rstat", build_vignettes = TRUE)
```

`build_vignettes = TRUE` also needs the packages knitr and rmarkdown, and pandoc, which RStudio includes.

## Functions

| Function | Problem | Result |
|---|---|---|
| `absp_solve(A, b)` | `A x = b`, any shape and rank, a basic solution | `x, rank` |
| `absp_minnorm(A, b)` | the same, the solution of minimum norm | `x, rank` |
| `absp_lstsq(A, b)` | least squares, any shape and rank, minimum norm | `x, rank` |
| `absp_lstsq_refined(A, b)` | the same for full rank, also square systems, correct to about 15 digits | `x, rank, change` |
| `absp_nullspace(A)`, `absp_rank(A)` | `A Z = 0`; numerical rank | a matrix; a number |
| `absp_kkt(G, g, C, c)` | minimise `1/2 x'G x - g'x` with `C x = c` (note the minus) | `x, multipliers, rank` |
| `absp_qp(G, g, A, b, C, d)` | the same with `A x = b`, `C x <= d`, `G` positive definite | `x, y, z, iterations` |
| `absp_qp_sequence(G, A, C)` | many programs `absp_qp` with the same matrices: `$solve(g, b, d)` starts from the solution before | `x, y, z, iterations` |
| `absp_feasible(A, b, C, d)` | a point with `A x = b`, `C x <= d`, or a proof that none exists | a vector |
| `absp_lp(A, b, c, upper)` | minimise `c'x` with `A x = b`, `0 <= x <= upper` | `x, y, objective, iterations` |
| `absp_stochastic(A, b, b_cov)` | mean and covariance of the solution when `b` is random; also conditioning of a normal law on `A x = b` | `x, cov, G, rank` |
| `absp_sparse_solve(A, b)` | `A x = b`, sparse `A` (package Matrix) of any shape and rank | `x, rank` |
| `absp_sparse_lstsq(A, b)` | least squares for a sparse `A` whose nonzeros are close together (bands, splines), any rank | `x, rank, residual` |
| `absp_sparse_minnorm(A, b)` | minimum norm, for the same matrices | `x, rank` |
| `absp_banded_solve(kl, ku, AB, b, last_cols, last_rows)` | `A x = b`, `A` a band, optionally with full columns and rows at the end; any shape and rank | `x, rank` |
| `absp_banded_rows(row, b, kl, ku)` | the same, with the rows computed by a function and not stored | `x, rank` |
| `absp_krylov(A, b, method)` | iterative: `"cg"`, `"gmres"`, `"lsqr"`, `"craig"` and the ABS forms `"abs-cg"`...; `"fridman"` for symmetric indefinite matrices, `"bicg"`; `A` may be a function | `x, iterations, residual, history` |
| `absp_sparse_kkt(G, g, C, c)` | as `absp_kkt`, for sparse matrices and few constraints | `x, multipliers, rank, iterations` |
| `absp_minimize(f, x0, gradient, A, b, C, d)` | minimise a smooth `f(x)` with `A x = b`, `C x <= d`; gradient optional | `x, y, z, value, iterations, evaluations` |
| `absp_sparse_minimize(f, x0, gradient, pattern)` | minimise a smooth `f(x)` of many unknowns, without constraints, whose Hessian has the given pattern | `x, value, gradient, iterations, evaluations` |
| `absp_sparse_secant(B, d, y)` | quasi-Newton update: a matrix `B1` with the pattern of `B` and `B1 d = y`; symmetric, definite or general | a matrix |
| `absp_nonlinear(f, x0, jacobian)` | `f(x) = 0`, n equations in n unknowns; derivatives optional | `x, residual, iterations, evaluations` |
| `absp_nonlinear_lstsq(f, x0, jacobian)` | minimise the sum of the squares of `f(x)` | `x, sum_squares, iterations, evaluations` |
| `absp_isolve(A, b)` | all the integer solutions of `A x = b`, exact | `x, nullspace, rank` |
| `absp_hermite(A)` | Hermite normal form `A U = [L 0]`, exact | `L, U, rank, pivot_rows` |
| `absp_iinequalities(A, b)` | all the integer solutions of `A x <= b`, exact, when the rows of `A` are independent | `points, steps, nullspace, complete` |
| `absp_ilp(A, b, c)` | minimise `c'x` with `A x <= b`, `x` integer, exact, when the rows of `A` are independent | `x, value, bound, ray` |
| `absp_stream(n, kind)` | equations one at a time: `$add(a, beta)`, `$x`, `$rank`, `$nullspace()` | |
| `absp_stream(n, "editable")` | also `$remove(i)`, `$rank_one(u, v)` for `A + u v'`, `$set_rhs(b)` | |

**Coming from the Python package**
([abs-numerical-methods-python](https://github.com/spedygiorgio/abs-numerical-methods-python)): names, arguments and results are the same, except that

* the functions have the prefix `absp_`, because `solve` and `rank` would hide those of base R;
* equations and rows are counted from 1;
* there is no single precision, which R does not have; complex matrices are accepted by the same functions;
* in `absp_krylov()` an operator is given by two functions, `A` and `At`, instead of an object;
* the exceptions are errors with a class, such as `absp_incompatible`, for `tryCatch()`: see `?absp_errors`;
* integers too large for R are texts with all the digits, which `gmp::as.bigz()` turns into numbers.

## When to use it

For one dense square system, `solve()` of base R is as accurate and faster. `abspack` is convenient when the matrix is
rectangular or singular, when you need the rank or the null space together with the solution, when the matrix is
ill conditioned and its numbers are exact (`absp_lstsq_refined`), and above all when equations arrive one at a time.

When only `g`, `b` and `d` of a quadratic program change, `absp_qp_sequence()` saves most of the steps. If speed is what you need there, the
solver DAQP is still 2 to 3.4 times faster than ours, both called from C++
([comparison](https://github.com/spedygiorgio/abs-numerical-methods-core/blob/main/docs/QP_SOLVERS.md) with quadprog, DAQP and qpOASES). To smooth
mortality tables use the package WH: with an ABS solver inside it gives the same results, not faster
([comparison](https://github.com/spedygiorgio/abs-numerical-methods-core/blob/main/docs/WHITTAKER_HENDERSON.md)).

The matrix products are done by the BLAS that R uses. The one distributed with R is slow on matrices with more than a few
hundred rows: an optimised one, such as OpenBLAS, speeds up this package and the rest of R.

## Development

The C++ library is in another repository,
[abs-numerical-methods-core](https://github.com/spedygiorgio/abs-numerical-methods-core), which also explains the methods, on its [web site](https://spedygiorgio.github.io/abs-numerical-methods-core/) too.
Here `src/core/` is a copy of the files needed, taken at the commit written in `src/core/COMMIT`. It is a copy, and not a
git submodule as in the Python package, because `install_github()` leaves submodules out. Do not change it by hand. To move to a newer
version, for example 2.3.0:

```
tools/update_core.sh ../abs-numerical-methods-core 2.3.0
```

The calls to the library are in `src/bindings.c`; checks of the arguments, errors and documentation are in `R/`. After changing the comments
that begin with `#'`, run `roxygen2::roxygenise()`, which writes `man/` and `NAMESPACE`. A release has the same version, and
the same tag, as the library and the Python package.

## Checks and releases

`R-CMD-check` runs on every pull request and push to `main`; NOTEs not listed in `cran-comments.md` block `feat` and
`fix` commits. `R-CMD-check-macos` is informational. To build the files to submit to CRAN, run Actions > `cran-release` >
"Run workflow" on `main`: it uploads the tarball, its MD5, the check logs and a draft of `cran-comments.md`.

## Licence

Apache 2.0.
