# Checks and conversions of the arguments.  The C code relies on them: what it receives must be a matrix or a
# vector of doubles (or of complex numbers, where they are allowed) of the right size.

wrong <- function(...) stop(sprintf(...), call. = FALSE)

# For the messages: "factor", or "complex" also when x is a matrix.
kind_of <- function(x) if (is.object(x)) class(x)[1] else typeof(x)

# Numbers as doubles, or as complex numbers with `complex = TRUE`, without attributes except the dimensions.
as_numbers <- function(x, name, complex = FALSE) {
  if (inherits(x, "integer64")) {
    wrong("%s contains numbers of class integer64: convert them with as.double()", name)
  }
  if (!is.numeric(x) && !is.logical(x) && !(complex && is.complex(x))) { # no texts, no factors
    wrong("%s must contain %snumbers, not %s", name, if (complex) "" else "real ", kind_of(x))
  }
  size <- dim(x)
  x <- if (complex) as.complex(x) else as.double(x)
  # The library checks this as well, but it cannot say the name that the argument has in R.
  if (!all(is.finite(x))) wrong("%s contains NA, NaN or infinity", name)
  dim(x) <- size
  x
}

# Input matrix, of the given size where one is given.
as_real_matrix <- function(x, name, rows = NULL, columns = NULL, complex = FALSE) {
  if (is.data.frame(x)) x <- as.matrix(x)
  if (length(dim(x)) != 2L || isS4(x)) wrong("%s must be a matrix; if it is of another kind, use as.matrix()", name)
  x <- as_numbers(x, name, complex)
  if (!is.null(rows) && nrow(x) != rows) wrong("%s must have %d rows, not %d", name, rows, nrow(x))
  if (!is.null(columns) && ncol(x) != columns) wrong("%s must have %d columns, not %d", name, columns, ncol(x))
  x
}

# Input vector of the given length.  A matrix with one column, or with one row, is accepted.
as_real_vector <- function(x, name, size, complex = FALSE) {
  if (length(dim(x)) == 2L && min(dim(x)) > 1L) wrong("%s must be a vector, not a matrix", name)
  x <- as_numbers(x, name, complex)
  dim(x) <- NULL
  if (length(x) != size) wrong("%s must have %d elements, not %d", name, size, length(x))
  x
}

# True if one of the arguments (matrices, vectors, data frames) contains complex numbers.
any_complex <- function(...) {
  any(vapply(list(...), function(x) is.complex(if (is.data.frame(x)) as.matrix(x) else x), NA))
}

# Symmetric matrix.  The library assumes the symmetry; rounding errors are forgiven.
as_symmetric <- function(x, name, size = NULL) {
  x <- as_real_matrix(x, name)
  if (nrow(x) != ncol(x)) wrong("%s must be square, not %d x %d", name, nrow(x), ncol(x))
  if (!is.null(size) && nrow(x) != size) wrong("%s must have %d rows, not %d", name, size, nrow(x))
  if (length(x) && max(abs(x - t(x))) > 1e-8 * max(abs(x))) wrong("%s must be symmetric", name)
  (x + t(x)) / 2
}

# Constraints M x = v or M x <= v; when they are not given, zero rows.
as_constraints <- function(M, v, n, names) {
  if (is.null(M) != is.null(v)) wrong("%s and %s must be given together", names[1], names[2])
  if (is.null(M)) {
    return(list(matrix(0, 0, n), numeric()))
  }
  M <- as_real_matrix(M, names[1], columns = n)
  list(M, as_real_vector(v, names[2], nrow(M)))
}

# Matrix as the C code wants it when it is sparse: a list with the size and the nonzero numbers, row by row.  The zeros
# stored in a matrix of the package Matrix are kept, and elements given twice are added.
# `col` counts from 0; the numbers of row i are those from row_ptr[i] + 1 to row_ptr[i + 1].
as_rows <- function(x, name) {
  if (isS4(x) && inherits(x, "Matrix")) { # of the package Matrix, which has loaded it if such an object exists
    if (!requireNamespace("Matrix", quietly = TRUE)) wrong("%s needs the package Matrix", name)
    # One property at a time, as the documentation of Matrix asks: compressed, of numbers, without implicit
    # entries (the other half of a symmetric matrix, a unit diagonal), by rows.
    for (kind in c("CsparseMatrix", "dMatrix", "generalMatrix", "RsparseMatrix")) x <- as(x, kind)
    return(list(
      m = x@Dim[1], n = x@Dim[2], row_ptr = x@p, col = x@j, val = as_numbers(x@x, name), names = x@Dimnames[[2]]
    ))
  }
  unknowns <- colnames(x)
  x <- as_real_matrix(x, name)
  n <- ncol(x)
  by_rows <- t(x)
  k <- which(by_rows != 0) - 1L
  list(
    m = nrow(x), n = n, row_ptr = c(0L, cumsum(tabulate(k %/% n + 1L, nrow(x)))), col = as.integer(k %% n),
    val = by_rows[k + 1L], names = unknowns
  )
}

# The number that the C library uses for a name; `names` are in the order of the library, which counts from 0.
as_choice <- function(x, names, what) {
  number <- if (is.character(x) && length(x) == 1L) match(x, names) else NA
  if (is.na(number)) wrong("%s must be one of %s", what, paste0("\"", names, "\"", collapse = ", "))
  number - 1L
}

as_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) wrong("%s must be TRUE or FALSE", name)
  x
}

# What a function of the user returned: `size` numbers.  NA, NaN and infinity are allowed: "not defined here".
as_values <- function(x, name, size) {
  if (!is.numeric(x) && !is.logical(x)) wrong("%s must return real numbers, not %s", name, kind_of(x))
  if (length(x) != size) wrong("%s must return %d numbers, not %d", name, size, length(x))
  as.double(x)
}

# The same for a matrix of derivatives, one row per equation.
as_derivatives <- function(x, name, rows, columns) {
  if (isS4(x)) x <- as.matrix(x)
  if (!identical(as.integer(dim(x)), c(as.integer(rows), as.integer(columns)))) {
    wrong("%s must return a matrix with %d rows and %d columns", name, rows, columns)
  }
  as_values(x, name, rows * columns)
}

is_number <- function(x) is.numeric(x) && length(x) == 1L && !is.na(x)

# NULL is the default of the library, which in C is asked for with a negative number.
as_tolerance <- function(x, name) {
  if (is.null(x)) {
    return(-1)
  }
  if (!is_number(x) || x < 0 || x == Inf) wrong("%s must be a finite number >= 0, or NULL for the default", name)
  as.double(x)
}

# A tolerance that the C function would replace by its default if it were not positive.
as_positive <- function(x, name = "tol") {
  if (!is_number(x) || x <= 0 || x == Inf) wrong("%s must be a positive number", name)
  as.double(x)
}

# A whole number between `lowest` and the largest integer of R.
as_count <- function(x, name, lowest = 1L) {
  if (!is_number(x) || x != round(x) || x < lowest || x > .Machine$integer.max) {
    wrong("%s must be a whole number, at least %d", name, lowest)
  }
  as.integer(x)
}

# Largest number of steps; 0 asks the C function for its default.
as_limit <- function(x, name = "max_iter") if (is.null(x)) 0L else as_count(x, name)

# Integers, as doubles when they are exact in a double, that is, up to 2^53, otherwise as texts.
as_whole <- function(x, name) {
  size <- dim(x)
  if (inherits(x, "bigz") || inherits(x, "integer64")) x <- as.character(x)
  if (is.character(x)) {
    if (!all(grepl("^[+-]?[0-9]+$", x))) wrong("%s must contain integers", name) # false for NA too
  } else {
    if (!is.numeric(x) && !(length(x) == 0L && is.logical(x))) {
      wrong("%s must contain integers, not %s", name, kind_of(x))
    }
    x <- as.double(x)
    if (!all(is.finite(x)) || any(x != round(x))) wrong("%s must contain integers", name)
    if (any(abs(x) > 2^53)) {
      wrong("%s has entries above 2^53, which R may already have rounded: write them as texts, such as \"9007199254740993\"", name)
    }
  }
  dim(x) <- size
  x
}

# Name of the unknowns, taken from the columns of a matrix, given to a vector or to the rows of a matrix.
with_names <- function(x, names) {
  if (is.null(names)) {
    return(x)
  }
  if (is.matrix(x)) rownames(x) <- names else names(x) <- names
  x
}
