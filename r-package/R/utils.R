## Conversion helpers between R and the Python backend.
##
## Two conversions bite silently and are centralized here.
##
## 1. R writes a bare 3 as a double, and the backend validates its integer
##    arguments strictly, so an uncoerced n_components raises an error from
##    scikit-learn rather than fitting. as_py_int() coerces and keeps NULL
##    passing through as Python's None.
##
## 2. A NAMED R list converts to a Python dict, not a list, and the backend
##    dispatches on type: a dict is rejected outright. as_view_list() strips
##    names from the list before it crosses over, and the names are kept on
##    the R side to label the results.

as_py_int <- function(x, what) {
  if (is.null(x)) return(NULL)
  if (length(x) != 1L || !is.numeric(x) || is.na(x)) {
    stop("`", what, "` must be a single number.", call. = FALSE)
  }
  if (x != round(x)) {
    stop("`", what, "` must be a whole number, not ", x, ".", call. = FALSE)
  }
  as.integer(x)
}

check_views <- function(X) {
  if (!is.list(X) || length(X) == 0L) {
    stop("`X` must be a non-empty list of matrices, one per view.", call. = FALSE)
  }
  if (!all(vapply(X, is.matrix, logical(1)))) {
    stop("Every element of `X` must be a matrix.", call. = FALSE)
  }
  if (!all(vapply(X, is.numeric, logical(1)))) {
    stop("Every element of `X` must be numeric.", call. = FALSE)
  }
  nr <- vapply(X, nrow, integer(1))
  if (length(unique(nr)) != 1L) {
    stop("All views must share the first mode, but they have ",
         paste(nr, collapse = ", "), " rows.", call. = FALSE)
  }
  neg <- vapply(X, function(v) any(v < 0, na.rm = TRUE), logical(1))
  if (any(neg)) {
    stop("Views must be non-negative; view(s) ",
         paste(which(neg), collapse = ", "), " contain negative values.",
         call. = FALSE)
  }
  invisible(TRUE)
}

## Strip names at both levels: the list's names would make it a Python dict,
## and each matrix's dimnames are dropped on conversion anyway. Both are
## reattached to the results afterwards.
as_view_list <- function(X) {
  lapply(unname(X), function(v) na_to_nan(unname(as.matrix(v))))
}

## R's NA is a signaling NaN, and NumPy raises "invalid value encountered" on
## arithmetic with one; a quiet NaN passes silently. The backend treats both as
## missing and returns the same fit, so NA is rewritten as NaN on the way in.
na_to_nan <- function(x) {
  if (anyNA(x)) x[is.na(x)] <- NaN
  x
}

view_labels <- function(X) {
  nm <- names(X)
  if (is.null(nm) || any(!nzchar(nm))) paste0("view", seq_along(X)) else nm
}

component_labels <- function(k) paste0("Comp ", seq_len(k))

## Reattach the names the conversion dropped.
label_loadings <- function(H, X) {
  out <- Map(function(h, v) {
    h <- as.matrix(h)
    dimnames(h) <- list(colnames(v), component_labels(ncol(h)))
    h
  }, H, X)
  names(out) <- view_labels(X)
  out
}

label_metascores <- function(B, X) {
  B <- as.matrix(B)
  dimnames(B) <- list(rownames(X[[1]]), component_labels(ncol(B)))
  B
}

## A starting point for ntf(): one matrix per mode, NULL allowed for a mode.
## Each matrix crosses over in C order: R stores column-major, and the backend
## coerces a supplied B to row-major only on the ISM path.
as_factor_list <- function(B, dims, k) {
  if (is.null(B)) return(NULL)
  if (!is.list(B) || length(B) != length(dims)) {
    stop("`B` must be a list with one matrix per mode of `X` (",
         length(dims), ").", call. = FALSE)
  }
  lapply(seq_along(dims), function(d) {
    b <- B[[d]]
    if (is.null(b)) return(NULL)
    b <- unname(as.matrix(b))
    if (!is.numeric(b) || !identical(dim(b), c(dims[d], k))) {
      stop("`B[[", d, "]]` must be a numeric matrix, ", dims[d], " by ", k,
           ".", call. = FALSE)
    }
    if (any(b < 0)) stop("`B` must be non-negative.", call. = FALSE)
    reticulate::np_array(b, order = "C")
  })
}

## One logical per mode, as a Python list of bool; NULL passes through.
as_py_flags <- function(x, n, what) {
  if (is.null(x)) return(NULL)
  if (!is.logical(x) || length(x) != n || anyNA(x)) {
    stop("`", what, "` must be a logical vector with one value per mode of ",
         "`X` (", n, ").", call. = FALSE)
  }
  as.list(x)
}

## A permutation of the modes, 1-based in R and 0-based in the backend.
as_py_perm <- function(x, n, what) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != n || !setequal(x, seq_len(n))) {
    stop("`", what, "` must be a permutation of 1:", n, ".", call. = FALSE)
  }
  as.list(as.integer(x) - 1L)
}

## Give a backend array the shape and dimnames of the input it mirrors.
label_like <- function(a, X) {
  a <- array(a, dim = dim(X))
  dimnames(a) <- dimnames(X)
  a
}

## One regularization strength per mode, as a Python list of float.
as_py_alpha <- function(x, n) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != n || anyNA(x) || any(x < 0 | x > 1)) {
    stop("`alpha` must hold one value between 0 and 1 per mode of `X` (",
         n, ").", call. = FALSE)
  }
  as.list(as.numeric(x))
}

