#' Non-negative tensor factorization
#'
#' Factorizes a single non-negative array of any order into one loading matrix
#' per mode, following the canonical polyadic (PARAFAC) form. For two or more
#' views sharing a mode, see \code{\link{ism}}.
#'
#' @param X A numeric, non-negative array or matrix. Missing values are
#'   permitted when \code{force_all_finite = FALSE}, and are excluded from the
#'   loss rather than imputed: the fit uses the observed entries alone.
#'   Dimnames, where present, label the corresponding loading matrix.
#' @param n_components Number of components to extract.
#' @param tol Convergence tolerance on the scaled projected-gradient violation.
#' @param max_iter Maximum iterations of the coordinate-descent fit.
#' @param init Initialization. \code{"nndsvd"}, the default, builds the
#'   starting point from a truncated SVD of the data; it is deterministic, so
#'   \code{random_state} has no effect on it. \code{"random"} starts from
#'   random values instead, which is what makes a multi-start search possible:
#'   refit with several values of \code{random_state} and keep the best.
#' @param random_state Seed for the random parts of the fit. Only has an effect
#'   with \code{init = "random"}.
#' @param force_all_finite Reject missing values. Set to \code{FALSE} to allow
#'   \code{NA} entries, which are then excluded from the loss. An entry of a
#'   mode with no observed value at all leaves that row of its loading matrix
#'   undetermined, and the backend warns.
#' @param verbose Verbosity of the backend: 0 is silent, 2 is most detailed.
#'
#' @return An object of class \code{"ntf"}: a list with elements
#'   \code{factors} (a list of matrices, one per mode of \code{X}; these are
#'   the mode factor matrices, called loadings in the PARAFAC literature,
#'   named \code{factors} here so that \code{loadings} means one thing
#'   across this package -- the per-view mappings returned by
#'   \code{\link{ism}}),
#'   \code{relative_error}, \code{n_components} and \code{n_iter}.
#'
#' @seealso \code{\link{ism}} for the multi-view case.
#'
#' @examples
#' if (enainem_available()) {
#'   set.seed(1)
#'   X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
#'   fit <- ntf(X, n_components = 2, random_state = 2)
#'   fit
#' }
#' @export
ntf <- function(X, n_components, init = c("nndsvd", "random"), tol = 1e-6,
                max_iter = 200, random_state = 0, force_all_finite = TRUE,
                verbose = 0) {
  require_backend()
  init <- match.arg(init)
  if (!is.numeric(X) || is.null(dim(X))) {
    stop("`X` must be a numeric array or matrix.", call. = FALSE)
  }
  if (any(X < 0, na.rm = TRUE)) {
    stop("`X` must be non-negative.", call. = FALSE)
  }
  k <- as_py_int(n_components, "n_components")
  if (k < 1L) stop("`n_components` must be at least 1.", call. = FALSE)

  model <- enainem_py$EnAInem(
    n_components  = k,
    init          = init,
    tol           = tol,
    max_iter      = as_py_int(max_iter, "max_iter"),
    random_state  = as_py_int(random_state, "random_state"),
    force_all_finite = isTRUE(force_all_finite),
    verbose       = as_py_int(verbose, "verbose")
  )

  dn <- dimnames(X)
  res <- model$fit_transform(unname(X))

  factors <- lapply(seq_along(res$B), function(d) {
    b <- as.matrix(res$B[[d]])
    dimnames(b) <- list(if (is.null(dn)) NULL else dn[[d]],
                        component_labels(ncol(b)))
    b
  })
  names(factors) <- if (is.null(names(dn))) paste0("mode", seq_along(factors)) else names(dn)

  structure(
    list(factors        = factors,
         relative_error = as.numeric(res$relative_error),
         n_components   = k,
         n_iter         = as.integer(res$n_iter),
         call           = match.call()),
    class = "ntf")
}

#' @describeIn ntf Print a short summary of the fit.
#' @param x An object of class \code{"ntf"}.
#' @param ... Ignored.
#' @export
print.ntf <- function(x, ...) {
  cat(sprintf("Non-negative tensor factorization: %d components, relative error %.4f\n",
              x$n_components, x$relative_error))
  for (nm in names(x$factors)) {
    cat(sprintf("  %-12s %4d levels\n", nm, nrow(x$factors[[nm]])))
  }
  invisible(x)
}
