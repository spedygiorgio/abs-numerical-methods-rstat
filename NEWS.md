# abspack 2.3.0

* `absp_qp_sequence()`: quadratic programs in sequence, with the same matrices and other right-hand sides. Each one starts from the
  constraints active at the solution before.
* `absp_lstsq_refined()`: when the columns of `A` differ by more than 1e10 in size, a very small unknown could be wrong and the
  result still be given as good, also depending on the processor. Now the result is right, or the error is `absp_not_converged`.
* `absp_krylov()`: two new methods that store no vectors, `"fridman"` for symmetric matrices, also indefinite, and `"bicg"` for
  any square matrix.
* `absp_krylov()` with `"abs-craig"`: far more reliable on ill-conditioned systems, thanks to a second projection where rounding
  errors require it (Abaffy 2016, 2017; Abaffy and Moriggia 2024).
* `absp_nonlinear_lstsq()`: a solution where the residuals are zero up to rounding, but not below 1e-14 because their terms are large, is now
  reported as converged.
* `absp_banded_solve()`: band matrices of any shape and rank, also with some full rows and columns at the end. `absp_banded_rows()`: the
  same with the rows computed one at a time by a function and never stored, for matrices full below the diagonal.
* `absp_sparse_lstsq()` and `absp_sparse_minnorm()`: least squares and minimum norm for band and staircase matrices of any rank.
* `absp_minnorm()` and `absp_lstsq()`: a matrix whose first rows (or columns) are ill-conditioned all together could be refused as
  incompatible although it is not, or give a wrong solution of minimum norm and a rank too large. Corrected.
* C library 2.3.0.

# abspack 2.2.0

* First version for R. It has all the functions of the Python package, on the library ABSPACK 2.2.0.
* `absp_minimize()`: minimum of a smooth function under linear equations and inequalities.
* `absp_sparse_minimize()`: minimum of a function of many unknowns whose Hessian is sparse. `absp_sparse_secant()`:
  quasi-Newton update of a sparse matrix (Spedicato and Zhao 1993, and others).
* `absp_iinequalities()` and `absp_ilp()`: all the integer solutions of `A x <= b`, and integer linear programming, exact,
  with at most as many inequalities as unknowns (Esmaeili, Mahdavi-Amiri and Spedicato 2001). New class of errors
  `absp_dependent_rows`.
* `absp_nonlinear_lstsq()`: also the method `"columns"` (Spedicato and Huang 1992).
* `absp_solve()`, `absp_minnorm()`, `absp_lstsq()`, `absp_nullspace()` and `absp_rank()` accept complex matrices.
* `absp_lp()` recognises problems without a solution, and the error carries the proof: `absp_incompatible` when no point
  satisfies the constraints, the new `absp_unbounded` when the objective decreases without limit. In the first
  development versions both were `absp_not_converged`.
* C library 2.2.0. With the default `dep_tol`, `absp_solve()` and `absp_nullspace()` no longer discard an
  equation whose new part is small only because of the units of the unknowns, and check the doubtful equations again at the
  end: five of the 151 Harwell-Boeing matrices now have the right rank. `absp_lstsq_refined()` no longer reports success when
  only the scaled unknowns have converged. `absp_lp()` and `absp_stochastic()` no longer fail with an internal error on small
  integer data; `absp_stochastic()` may signal `absp_not_converged` when numbers at the limits of double precision spoil a step.
