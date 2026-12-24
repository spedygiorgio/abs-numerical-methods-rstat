# abspack 2.2.0.9000 (not released yet)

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
