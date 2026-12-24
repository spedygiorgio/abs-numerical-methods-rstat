#' Errors of the package
#'
#' Wrong arguments give an ordinary error. When the arguments are fine and the *problem* is not, the error has
#' one of the classes below, so that [tryCatch()] can tell them apart.
#'
#' | Class | Meaning |
#' |---|---|
#' | `absp_incompatible` | the equations, or the constraints, contradict each other |
#' | `absp_no_integer_solution` | there are real solutions, but no integer one; it is also `absp_incompatible` |
#' | `absp_unbounded` | the objective decreases without limit: there is no minimum |
#' | `absp_singular` | the minimiser does not exist or is not unique |
#' | `absp_not_positive_definite` | the matrix is not positive definite |
#' | `absp_dependent_rows` | the rows of the matrix are linearly dependent, or more than its columns: the method does not apply |
#' | `absp_not_converged` | the iteration stopped before reaching the tolerance |
#'
#' All of them are also `absp_error`. The element `result` of the error is what was computed in spite of the
#' problem, when it is of use, otherwise `NULL`. The page of each function says what it contains.
#'
#' @name absp_errors
#' @examples
#' A <- rbind(c(1, 1), c(1, 1))
#' tryCatch(
#'   absp_solve(A, c(1, 2)),
#'   absp_incompatible = function(e) {
#'     message("No exact solution: least squares instead")
#'     absp_lstsq(A, c(1, 2))
#'   }
#' )
NULL

# Classes of the errors, for the positive values of the status (enum in abspack.h).  6 and 7 never arrive here: the
# first is the answer to a question asked by the C code, the second an error of a function of the user.
problem_classes <- list(
  "absp_incompatible",
  "absp_singular",
  "absp_not_converged",
  "absp_not_positive_definite",
  c("absp_no_integer_solution", "absp_incompatible"),
  NULL,
  NULL,
  "absp_unbounded",
  "absp_dependent_rows"
)

# Turns a status different from 0 into an error.  `answer` is the list made by the C code, `result` what was
# computed in spite of the problem.
check_status <- function(answer, result = NULL) {
  status <- answer$status
  if (status == 0L) {
    return(invisible())
  }
  if (status > 0L && status <= length(problem_classes) && !is.null(problem_classes[[status]])) {
    stop(structure(
      class = c(problem_classes[[status]], "absp_error", "error", "condition"),
      list(message = answer$message, call = NULL, result = result)
    ))
  }
  stop(sprintf("abspack, status %d: %s", status, answer$message), call. = FALSE)
}
