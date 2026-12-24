#' Integrated Sources Model
#'
#' Factorizes several non-negative views that share their first mode into one
#' set of metascores, common to all views, and one loading matrix per view.
#' Structure shared between the views is carried by the metascores; structure
#' specific to a view is carried by that view's loadings.
#'
#' @param X A list of numeric, non-negative matrices, one per view, all with
#'   the same number of rows. Missing values are permitted when
#'   \code{force_all_finite = FALSE} and are excluded from the loss rather than
#'   imputed; a row with no observed value in some view is refused, since a
#'   view that is wholly missing for an observation cannot contribute to it. Row names of the first view label the metascores
#'   and each view's column names label its loadings. If the list is named,
#'   those names label the views in the result.
#' @param n_components Number of components to extract.
#' @param n_embed Dimension of the embedding used internally. Defaults to
#'   \code{n_components}; a supplied \code{B} is ignored unless the two are
#'   equal.
#' @param init Initialization. \code{"nndsvd"}, the default, builds the
#'   starting point from a truncated SVD of the data; it is deterministic, so
#'   \code{random_state} has no effect on it. \code{"random"} instead starts
#'   the preliminary NMF on the concatenated views from random values, which
#'   makes a multi-start search possible: refit with several values of
#'   \code{random_state} and keep the best. Only that one step is randomized;
#'   everything after it runs from the data-driven initialization, so a
#'   difference between two fits is attributable to the starting point alone.
#'   Ignored when \code{B} is supplied, which sets the starting point directly.
#' @param B Optional starting metascores, a matrix with \code{nrow(X[[1]])}
#'   rows and \code{n_components} columns. Supply this to run the fit from a
#'   chosen starting point, for instance one carried over from another fit.
#'   With the default \code{init}, the fit is deterministic: the initialization
#'   is built from the data and the backend gives its internal SVD a fixed
#'   seed, so varying \code{random_state} alone changes nothing. Supplying
#'   \code{B}, resampling the rows, or \code{init = "random"} are the three
#'   ways to explore alternative solutions.
#' @param update Whether the supplied \code{B} is updated during fitting.
#'   Ignored when \code{B} is \code{NULL}. Note that this does not hold
#'   \code{B} exactly fixed: the multiplicative updates inside each view still
#'   move it, though typically only by a small amount once columns are
#'   normalized.
#' @param H_mask Optional list of 0/1 matrices, one per view, each with
#'   \code{ncol(X[[i]])} rows and \code{n_components} columns, forcing the
#'   masked loadings to zero. Requires \code{n_embed == n_components}.
#' @param tol Convergence tolerance on the scaled projected-gradient violation.
#' @param max_iter Maximum iterations of the inner coordinate-descent fits.
#' @param random_state Seed for the random parts of the fit. Only has an
#'   effect with \code{init = "random"}.
#' @param force_all_finite Reject missing values. Set to \code{FALSE} to allow
#'   \code{NA} entries, which are then excluded from the loss.
#' @param sparsity_coeff Multiplier applied to the inverse Herfindahl index
#'   when sparsifying the loadings. Larger values give sparser loadings.
#' @param max_iter_int Maximum number of integration rounds (the
#'   straightening loop).
#' @param n_iter_mult Number of multiplicative updates applied in each
#'   embedding step.
#' @param use_fast_mult_rules Use the shared matrix estimate in the
#'   multiplicative updates of the metascores and the mappings.
#' @param update_embed Whether the factor matrix of the embedding space is
#'   updated during integration.
#' @param use_randomized_svd Use a randomized SVD in the \code{"nndsvd"}
#'   initialization.
#' @param shuffle Visit the components in a random order inside the solver,
#'   redrawn at every sweep. The fit then depends on \code{random_state}
#'   whatever \code{init} is: refit over several seeds to see how far a
#'   solution depends on the order of its components.
#' @param warn_convergence Warn when a fit stops at \code{max_iter} without
#'   reaching \code{tol}. Off by default; compare \code{n_iter} with
#'   \code{max_iter} to check a fit without it. No other warning is affected.
#' @param verbose Verbosity of the backend: 0 is silent, 2 is most detailed.
#'
#' @details Outlier resistance (\code{robust} in \code{\link{ntf}}) is not
#'   offered here: the backend does not apply it to ISM.
#'
#' @return An object of class \code{"ism"}: a list with elements
#'   \code{metascores} (a matrix, rows by components), \code{factors} (the
#'   shared-mode factors as a list, of length 1 today), \code{loadings} (a
#'   list of matrices, one per view, sites by components), \code{hhii} (the
#'   effective number of loaded entries per component), \code{H_embed},
#'   \code{Q_embed} and \code{X_embed} (the loadings, the view loadings and
#'   the embedded views in the embedding space), \code{relative_error},
#'   \code{n_components} and \code{n_iter}.
#'
#' @references Fogel, P., Geissler, C. and Luta, G. enAInem: non-negative
#'   tensor factorization for multiway and multi-view data.
#'
#' @seealso \code{\link{ntf}} for the single-tensor case,
#'   \code{\link{install_enainem}} to install the Python backend.
#'
#' @examples
#' if (enainem_available()) {
#'   set.seed(1)
#'   shared <- matrix(rexp(60 * 2), 60, 2)
#'   mk <- function(p, nms) {
#'     m <- shared %*% matrix(rexp(2 * p), 2, p) + matrix(runif(60 * p), 60, p) * 0.1
#'     dimnames(m) <- list(paste0("row", 1:60), nms)
#'     m
#'   }
#'   X <- list(male = mk(4, c("lung", "liver", "stomach", "prostate")),
#'             female = mk(4, c("lung", "liver", "stomach", "ovary")))
#'   fit <- ism(X, n_components = 2, random_state = 2)
#'   fit
#'   round(fit$loadings$male, 2)
#' }
#' @export
ism <- function(X, n_components, n_embed = n_components,
                init = c("nndsvd", "random"), B = NULL,
                update = TRUE, H_mask = NULL, tol = 1e-6, max_iter = 200,
                random_state = 0, force_all_finite = TRUE,
                sparsity_coeff = 0.8, max_iter_int = 20, n_iter_mult = 200,
                use_fast_mult_rules = TRUE, update_embed = TRUE,
                use_randomized_svd = FALSE, shuffle = FALSE,
                warn_convergence = FALSE, verbose = 0) {
  require_backend()
  init <- match.arg(init)
  check_views(X)
  k <- as_py_int(n_components, "n_components")
  if (k < 1L) stop("`n_components` must be at least 1.", call. = FALSE)

  if (!is.null(B)) {
    B <- as.matrix(B)
    if (!identical(dim(B), c(nrow(X[[1]]), k))) {
      stop("`B` must be ", nrow(X[[1]]), " by ", k, ", but is ",
           nrow(B), " by ", ncol(B), ".", call. = FALSE)
    }
    if (any(B < 0)) stop("`B` must be non-negative.", call. = FALSE)
  }

  if (!is.null(H_mask)) {
    if (!is.list(H_mask) || length(H_mask) != length(X)) {
      stop("`H_mask` must be a list with one matrix per view.", call. = FALSE)
    }
    ok <- mapply(function(m, v) identical(dim(as.matrix(m)), c(ncol(v), k)),
                 H_mask, X)
    if (!all(ok)) {
      stop("Each `H_mask` element must have as many rows as its view has ",
           "columns, and `n_components` columns.", call. = FALSE)
    }
    H_mask <- lapply(unname(H_mask), function(m) unname(as.matrix(m)))
  }

  model <- enainem_py$EnAInem(
    n_components   = k,
    n_embed        = as_py_int(n_embed, "n_embed"),
    init           = if (is.null(B)) init else "custom",
    tol            = tol,
    max_iter       = as_py_int(max_iter, "max_iter"),
    random_state   = as_py_int(random_state, "random_state"),
    force_all_finite = isTRUE(force_all_finite),
    sparsity_coeff = sparsity_coeff,
    max_iter_int   = as_py_int(max_iter_int, "max_iter_int"),
    n_iter_mult    = as_py_int(n_iter_mult, "n_iter_mult"),
    use_fast_mult_rules = isTRUE(use_fast_mult_rules),
    update_embed   = isTRUE(update_embed),
    use_randomized_svd = isTRUE(use_randomized_svd),
    shuffle        = isTRUE(shuffle),
    warn_convergence = isTRUE(warn_convergence),
    verbose        = as_py_int(verbose, "verbose"),
    H_mask         = H_mask
  )

  views <- as_view_list(X)
  res <- if (is.null(B)) {
    model$fit_transform(views)
  } else {
    model$fit_transform(views, B = unname(B), update = isTRUE(update))
  }

  structure(
    list(metascores     = label_metascores(res$B[[1]], X),
         # The shared-mode factors as a list, the name and shape ntf() uses.
         # One shared mode today, so length 1 and metascores is its single
         # element. Should ISM later integrate tensors sharing all but one
         # mode, this list grows and no new name is introduced.
         factors        = list(label_metascores(res$B[[1]], X)),
         loadings       = label_loadings(res$B[[2]], X),
         hhii           = stats::setNames(as.integer(res$HHIi),
                                          component_labels(k)),
         H_embed        = res$H_embed,
         Q_embed        = res$Q_embed,
         X_embed        = res$X_embed,
         relative_error = as.numeric(res$relative_error),
         n_components   = k,
         n_iter         = as.integer(res$n_iter),
         call           = match.call()),
    class = "ism")
}

#' @describeIn ism Print a short summary of the fit.
#' @param x An object of class \code{"ism"}.
#' @param ... Ignored.
#' @export
print.ism <- function(x, ...) {
  cat(sprintf("Integrated Sources Model: %d components, relative error %.4f\n",
              x$n_components, x$relative_error))
  cat(sprintf("  shared mode: %d rows\n", nrow(x$metascores)))
  for (nm in names(x$loadings)) {
    cat(sprintf("  view %-12s %4d columns\n", nm, nrow(x$loadings[[nm]])))
  }
  invisible(x)
}

#' @describeIn ism Tabulate each component's loading mass by view.
#' @param object An object of class \code{"ism"}.
#' @export
summary.ism <- function(object, ...) {
  mass <- vapply(object$loadings,
                 function(h) colSums(abs(h)), numeric(object$n_components))
  if (is.null(dim(mass))) mass <- matrix(mass, nrow = object$n_components)
  out <- data.frame(component = component_labels(object$n_components),
                    hhii = as.integer(object$hhii), mass,
                    row.names = NULL, check.names = FALSE)
  names(out)[-(1:2)] <- paste0("mass_", names(object$loadings))
  structure(list(table = out, fit = object), class = "summary.ism")
}

#' @export
print.summary.ism <- function(x, ...) {
  print(x$fit)
  cat("\n")
  print(x$table, row.names = FALSE, digits = 3)
  invisible(x)
}
