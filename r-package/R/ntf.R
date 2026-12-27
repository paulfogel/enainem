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
#'   \code{random_state} has no effect on it. \code{"nndsvda"} is
#'   \code{"nndsvd"} with its zeros filled with the mean of the data, the
#'   better start for dense data such as images. \code{"random"} starts from
#'   random values instead, which is what makes a multi-start search possible:
#'   refit with several values of \code{random_state} and keep the best.
#'   Ignored when \code{B} is supplied. Under \code{robust = TRUE} the
#'   detection of outliers always starts at random, and \code{init} sets the
#'   start of the refit that follows.
#' @param B Optional starting point: a list with one matrix per mode of
#'   \code{X}, each with as many rows as that mode has levels and
#'   \code{n_components} columns. An element may be \code{NULL}, in which case
#'   that mode starts from a constant. Ignored, with a warning, under
#'   \code{robust = TRUE}.
#' @param update Logical vector, one value per mode: whether that mode's
#'   factor matrix is updated during the fit. \code{FALSE} holds a supplied
#'   matrix fixed up to the scale of its columns, which the backend
#'   renormalizes across modes. The default updates every mode.
#' @param alpha Regularization strength, one value per mode, each between 0
#'   and 1; zero leaves a mode unpenalized. The penalty on a mode is scaled by
#'   the product of the sizes of the other modes, so one value means the same
#'   strength on every mode. When only some modes are penalized, the columns
#'   of the others are held at a fixed length, which is what makes the
#'   penalty hold.
#' @param l1_ratio Mix of the penalty, between 0 and 1: 1 is L1, which makes
#'   the penalized factors sparse; 0 is L2; between, a combination.
#' @param random_state Seed for the random parts of the fit. Has an effect
#'   with \code{init = "random"}, and always under \code{robust = TRUE}.
#' @param force_all_finite Reject missing values. Set to \code{FALSE} to allow
#'   \code{NA} entries, which are then excluded from the loss. An entry of a
#'   mode with no observed value at all leaves that row of its loading matrix
#'   undetermined, and the backend warns.
#' @param robust Fit without the outliers (Target Polish). Outlying entries
#'   are detected, masked, and the factors come from a refit on the entries
#'   that remain; \code{outliers} in the result marks the rejected entries.
#'   Not a free default: on data with no outliers it still removes entries
#'   and costs accuracy. Stops with an error when no refit stays on the scale
#'   of the data, rather than return factors that cannot be trusted. On a
#'   sparse array of three modes or more, some fits are poor without any sign
#'   of it; check them with \code{holdout} and \code{holdout_cut}.
#' @param holdout Hide a share of the observed entries, drawn at random, fit
#'   the rest, and report in \code{holdout_error} the relative error on the
#'   hidden entries; the fit then continues on all entries from where it
#'   stands. \code{TRUE} hides 10\%; a number in (0, 0.5] hides that share.
#'   The error says how well the model predicts entries it has not seen,
#'   which also makes it a criterion for choosing \code{n_components}. It is
#'   reported, not acted on, unless \code{holdout_cut} is set. A fit on part
#'   of the entries takes several times longer.
#' @param holdout_cut Refuse a fit whose relative error on the hidden entries
#'   exceeds this value. Requires \code{holdout}. Such a fit is tried once
#'   more on a second random draw of hidden entries, and the call stops with
#'   an error if that fails too. \code{NULL}, the default, reports the error
#'   and refuses nothing. The value depends on the data: 0.05 suits data that
#'   a sound fit reproduces to within a few percent; otherwise fit once with
#'   \code{holdout = TRUE} and no cut, and set the cut somewhat above the
#'   \code{holdout_error} obtained. Recommended with \code{robust = TRUE} on
#'   sparse arrays of three modes or more; on a matrix the error on hidden
#'   entries separates sound fits from poor ones badly.
#' @param target_polish_tau Weight below which an entry is treated as an
#'   outlier, used only under \code{robust = TRUE}. \code{NULL}, the default,
#'   means 0.1 for a matrix and 0.01 for an array of three modes or more.
#'   With \code{adaptive_tau = TRUE} it is the lowest value the threshold can
#'   take. The threshold sets the share of outliers the detector tolerates:
#'   outliers of equal size are detected only if their share of the entries
#'   is below \code{1 / log(1 / target_polish_tau)}, about 22\% at 0.01 and
#'   43\% at 0.1, and outliers of unequal size at a smaller share. A higher
#'   value sets aside more sound entries when outliers are few: lower it when
#'   outliers are expected to be rare, particularly on sparse data fitted at
#'   a generous rank.
#' @param adaptive_tau Raise the threshold when the rejected entries
#'   concentrate onto whole lines, which is how line-wise corruption shows.
#'   A line that is then at least 90\% rejected is rejected whole. \code{tau}
#'   in the result is the threshold used. \code{FALSE} keeps the threshold
#'   fixed.
#' @param n_restarts Number of refits under \code{robust = TRUE}, the one that
#'   fits the kept entries best being returned.
#' @param use_randomized_svd Use a randomized SVD in the \code{"nndsvd"}
#'   initialization.
#' @param dim_order Order in which the modes are taken by the \code{"nndsvd"}
#'   initialization, as a permutation of \code{1:length(dim(X))}. By default
#'   modes are taken by decreasing size. The factors are returned in the order
#'   of the modes of \code{X} whatever this is.
#' @param shuffle Visit the components in a random order inside the solver,
#'   redrawn at every sweep. The fit then depends on \code{random_state}
#'   whatever \code{init} is: refit over several seeds to see how far a
#'   solution depends on the order of its components.
#' @param warn_convergence Warn when a fit stops at \code{max_iter} without
#'   reaching \code{tol}. Off by default; compare \code{n_iter} with
#'   \code{max_iter} to check a fit without it. No other warning is affected.
#' @param verbose Verbosity of the backend: 0 is silent, 2 is most detailed.
#'
#' @return An object of class \code{"ntf"}: a list with elements
#'   \code{factors} (a list of matrices, one per mode of \code{X}; these are
#'   the mode factor matrices, called loadings in the PARAFAC literature,
#'   named \code{factors} here so that \code{loadings} means one thing
#'   across this package -- the per-view mappings returned by
#'   \code{\link{ism}}),
#'   \code{relative_error}, \code{violation} (the stopping criterion at
#'   convergence), \code{n_components} and \code{n_iter}. Under
#'   \code{robust = TRUE} it also holds \code{outliers} and \code{used},
#'   logical matrices shaped like \code{X} marking the entries the fit
#'   rejected and kept, and \code{relative_error} is computed over the kept
#'   entries. \code{holdout_error} is present whenever entries were held out.
#'
#' @seealso \code{\link{ism}} for the multi-view case.
#'
#' @examples
#' if (enainem_available()) {
#'   set.seed(1)
#'   X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
#'   fit <- ntf(X, n_components = 2, random_state = 2)
#'   fit
#'   dim(fitted(fit))
#' }
#' @export
ntf <- function(X, n_components, init = c("nndsvd", "nndsvda", "random"), B = NULL,
                update = NULL, alpha = NULL, l1_ratio = 1, tol = 1e-6, max_iter = 200, random_state = 0,
                force_all_finite = TRUE, robust = FALSE, holdout = FALSE,
                holdout_cut = NULL, target_polish_tau = NULL,
                adaptive_tau = TRUE, n_restarts = 1,
                use_randomized_svd = FALSE, dim_order = NULL,
                shuffle = FALSE, warn_convergence = FALSE, verbose = 0) {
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
  n_modes <- length(dim(X))

  robust <- isTRUE(robust)
  if (!is.logical(holdout)) {
    if (!is.numeric(holdout) || length(holdout) != 1L || is.na(holdout) ||
        holdout <= 0 || holdout > 0.5) {
      stop("`holdout` must be TRUE, FALSE or a number in (0, 0.5].", call. = FALSE)
    }
    holdout <- as.numeric(holdout)
  } else {
    holdout <- isTRUE(holdout)
  }
  if (!is.null(holdout_cut)) {
    if (!is.numeric(holdout_cut) || length(holdout_cut) != 1L ||
        is.na(holdout_cut) || holdout_cut <= 0) {
      stop("`holdout_cut` must be NULL or a positive number.", call. = FALSE)
    }
    if (identical(holdout, FALSE)) {
      stop("`holdout_cut` requires `holdout`: set `holdout = TRUE`, or the ",
           "share of entries to hide.", call. = FALSE)
    }
    holdout_cut <- as.numeric(holdout_cut)
  }
  if (!is.null(target_polish_tau)) {
    if (!is.numeric(target_polish_tau) || length(target_polish_tau) != 1L ||
        is.na(target_polish_tau) || target_polish_tau <= 0 ||
        target_polish_tau >= 1) {
      stop("`target_polish_tau` must be NULL or a number between 0 and 1.",
           call. = FALSE)
    }
    target_polish_tau <- as.numeric(target_polish_tau)
  }
  if (robust && !is.null(B)) {
    warning("`B` is ignored under `robust = TRUE`.", call. = FALSE)
    B <- NULL
  }
  B <- as_factor_list(B, dim(X), k)
  update <- as_py_flags(update, n_modes, "update")
  dim_order <- as_py_perm(dim_order, n_modes, "dim_order")
  alpha <- as_py_alpha(alpha, n_modes)

  model <- enainem_py$EnAInem(
    n_components  = k,
    init          = if (is.null(B)) init else "custom",
    tol           = tol,
    max_iter      = as_py_int(max_iter, "max_iter"),
    random_state  = as_py_int(random_state, "random_state"),
    force_all_finite = isTRUE(force_all_finite),
    robust        = robust,
    holdout       = holdout,
    holdout_cut   = holdout_cut,
    target_polish_tau = target_polish_tau,
    adaptive_tau  = isTRUE(adaptive_tau),
    n_restarts    = as_py_int(n_restarts, "n_restarts"),
    use_randomized_svd = isTRUE(use_randomized_svd),
    dim_order     = dim_order,
    shuffle       = isTRUE(shuffle),
    warn_convergence = isTRUE(warn_convergence),
    verbose       = as_py_int(verbose, "verbose")
  )

  dn <- dimnames(X)
  res <- model$fit_transform(na_to_nan(unname(X)), B = B, update = update,
                             alpha = alpha, l1_ratio = l1_ratio)

  factors <- lapply(seq_along(res$B), function(d) {
    b <- as.matrix(res$B[[d]])
    dimnames(b) <- list(if (is.null(dn)) NULL else dn[[d]],
                        component_labels(ncol(b)))
    b
  })
  names(factors) <- if (is.null(names(dn))) paste0("mode", seq_along(factors)) else names(dn)

  out <- list(factors        = factors,
              relative_error = as.numeric(res$relative_error),
              violation      = as.numeric(res$violation),
              n_components   = k,
              n_iter         = as.integer(res$n_iter))
  if (robust) {
    out$outliers <- label_like(model$outliers_, X)
    out$used     <- label_like(model$used_, X)
    out$tau      <- as.numeric(model$tau_)
  }
  if (reticulate::py_has_attr(model, "holdout_error_") &&
      !is.null(model$holdout_error_)) {
    out$holdout_error <- as.numeric(model$holdout_error_)
  }
  out$call <- match.call()
  structure(out, class = "ntf")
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
  if (!is.null(x$outliers)) {
    cat(sprintf("  robust fit: %d of %d entries rejected\n",
                sum(x$outliers), length(x$outliers)))
  }
  invisible(x)
}

#' @describeIn ntf Reconstruct the array from the factors, as the backend's
#'   \code{generate_tensor} does. Dimnames of the input are restored.
#' @param object An object of class \code{"ntf"}.
#' @importFrom stats fitted
#' @export
fitted.ntf <- function(object, ...) {
  require_backend()
  model <- enainem_py$EnAInem(n_components = as_py_int(object$n_components,
                                                       "n_components"))
  out <- model$generate_tensor(lapply(unname(object$factors), unname))
  dn <- lapply(object$factors, rownames)
  if (identical(names(dn), paste0("mode", seq_along(dn)))) dn <- unname(dn)
  dimnames(out) <- dn
  out
}
