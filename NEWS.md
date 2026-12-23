# abspack 2.2.0.9000 (not released yet)

* First version for R. It has all the functions of the Python package, on the library ABSPACK 2.2.0.
* `absp_minimize()`: minimum of a smooth function under linear equations and inequalities.
* `absp_solve()`, `absp_minnorm()`, `absp_lstsq()`, `absp_nullspace()` and `absp_rank()` accept complex matrices.
* `absp_lp()` recognises problems without a solution, and the error carries the proof: `absp_incompatible` when no point
  satisfies the constraints, the new `absp_unbounded` when the objective decreases without limit. In the first
  development versions both were `absp_not_converged`.
