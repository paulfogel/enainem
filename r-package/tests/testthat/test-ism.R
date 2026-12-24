# The backend is a Python module, which CRAN's check machines need not have.
# Every test that touches it skips rather than fails when it is absent.
skip_without_backend <- function() {
  skip_if_not(enainem_available(), "enainem Python module not available")
}

make_views <- function(n = 60, k = 2) {
  set.seed(1)
  shared <- matrix(rexp(n * k), n, k)
  mk <- function(sites) {
    m <- shared %*% matrix(rexp(k * length(sites)), k, length(sites)) +
      matrix(runif(n * length(sites)), n, length(sites)) * 0.1
    dimnames(m) <- list(paste0("row", seq_len(n)), sites)
    m
  }
  list(male   = mk(c("lung", "liver", "stomach", "prostate")),
       female = mk(c("lung", "liver", "stomach", "ovary")))
}

test_that("ism returns a labeled fit", {
  skip_without_backend()
  X <- make_views()
  fit <- ism(X, n_components = 2, random_state = 2)
  expect_s3_class(fit, "ism")
  expect_equal(dim(fit$metascores), c(60L, 2L))
  expect_equal(rownames(fit$metascores), rownames(X$male))
  expect_named(fit$loadings, c("male", "female"))
  expect_equal(rownames(fit$loadings$female), colnames(X$female))
  expect_equal(colnames(fit$loadings$male), c("Comp 1", "Comp 2"))
  expect_true(fit$relative_error > 0 && fit$relative_error < 1)
})

test_that("a double n_components is accepted", {
  # R writes a bare 2 as a double; the backend rejects non-integers, so the
  # wrapper must coerce. This is the regression test for that coercion.
  skip_without_backend()
  expect_s3_class(ism(make_views(), n_components = 2), "ism")
})

test_that("a named list of views is accepted", {
  # A named R list converts to a Python dict, which the backend rejects.
  skip_without_backend()
  X <- make_views()
  expect_s3_class(ism(X, n_components = 2), "ism")
  expect_s3_class(ism(unname(X), n_components = 2), "ism")
})

test_that("supplying B runs from that starting point", {
  # The regression this guards against gave roughly three times the reference
  # error, so the tolerance need not be tight; on a toy problem this small the
  # two fits differ by a percent or so in either direction as a matter of
  # course. B also crosses to Python column-major from R, which used to be
  # enough on its own to wreck the fit.
  skip_without_backend()
  X <- make_views()
  ref <- ism(X, n_components = 2, random_state = 2)
  out <- ism(X, n_components = 2, B = ref$metascores, random_state = 2)
  expect_s3_class(out, "ism")
  expect_lt(out$relative_error, ref$relative_error * 1.25)
})

test_that("random starts give a usable fit", {
  skip_without_backend()
  X <- make_views()
  set.seed(42)
  B <- matrix(runif(nrow(X$male) * 2), nrow(X$male), 2)
  expect_s3_class(ism(X, n_components = 2, B = B), "ism")
})

test_that("H_mask forces the masked loadings to zero", {
  skip_without_backend()
  X <- make_views()
  mask <- lapply(X, function(v) matrix(1, ncol(v), 2))
  mask$male[1:2, 1] <- 0
  fit <- ism(X, n_components = 2, H_mask = mask)
  expect_true(all(fit$loadings$male[1:2, 1] == 0))
})

test_that("summary tabulates mass by view", {
  skip_without_backend()
  s <- summary(ism(make_views(), n_components = 2))
  expect_s3_class(s, "summary.ism")
  expect_true(all(c("mass_male", "mass_female") %in% names(s$table)))
})

test_that("bad input is rejected before Python is touched", {
  X <- make_views()
  expect_error(ism(X[[1]], n_components = 2), "list of matrices")
  expect_error(ism(list(X$male, X$female[1:10, ]), n_components = 2), "share the first mode")
  neg <- X; neg$male[1, 1] <- -1
  expect_error(ism(neg, n_components = 2), "non-negative")
  expect_error(ism(X, n_components = 2.5), "whole number")
  expect_error(ism(X, n_components = 2, B = matrix(1, 3, 3)), "must be 60 by 2")
})

test_that("scattered missing values are fitted", {
  skip_without_backend()
  set.seed(6)
  shared <- matrix(rexp(150 * 3), 150, 3)
  mk <- function(p) {
    m <- shared %*% matrix(rexp(3 * p), 3, p)
    m + matrix(runif(150 * p), 150, p) * 0.02 * mean(m)
  }
  X <- list(a = mk(20), b = mk(16))
  X$a[matrix(runif(length(X$a)) < 0.15, nrow(X$a))] <- NA

  fit <- ism(X, n_components = 3, force_all_finite = FALSE, random_state = 0)
  expect_false(any(is.na(fit$metascores)))
  expect_lt(fit$relative_error, 1)
})

test_that("a view wholly missing for some rows is refused", {
  skip_without_backend()
  set.seed(7)
  shared <- matrix(rexp(80 * 2), 80, 2)
  mk <- function(p) shared %*% matrix(rexp(2 * p), 2, p) + 0.01
  X <- list(a = mk(10), b = mk(8))
  X$b[1:20, ] <- NA        # these rows have nothing to contribute in view b

  expect_error(ism(X, n_components = 2, force_all_finite = FALSE))
})

test_that("init is exposed and random starts vary the fit", {
  skip_if_not(enainem_available())
  set.seed(1)
  shared <- matrix(rexp(80 * 3), 80, 3)
  X <- lapply(c(9, 7), function(p)
    shared %*% matrix(rexp(3 * p), 3, p) + matrix(runif(80 * p), 80, p) * 0.4)

  fixed <- vapply(0:2, function(s)
    ism(X, 3, random_state = s)$relative_error, numeric(1))
  expect_equal(length(unique(round(fixed, 12))), 1L)

  varied <- vapply(0:2, function(s)
    ism(X, 3, init = "random", random_state = s)$relative_error, numeric(1))
  expect_gt(max(varied) - min(varied), 1e-6)

  expect_error(ism(X, 3, init = "nnsvd"), "arg")
})

test_that("factors is the shared-mode list, matching ntf()", {
  skip_if_not(enainem_available())
  set.seed(4)
  shared <- matrix(rexp(60 * 2), 60, 2)
  X <- lapply(c(8, 6), function(p) shared %*% matrix(rexp(2 * p), 2, p))
  fit <- ism(X, 2)
  expect_type(fit$factors, "list")
  expect_length(fit$factors, 1L)
  expect_identical(fit$factors[[1]], fit$metascores)
  # loadings means per-view mappings here, and nothing else in the package
  expect_length(fit$loadings, 2L)
})

test_that("the integration settings reach the backend", {
  skip_without_backend()
  X <- make_views()
  ref <- ism(X, n_components = 2)
  # Fewer multiplicative updates per embedding step is a different fit.
  short <- ism(X, n_components = 2, n_iter_mult = 50)
  expect_false(isTRUE(all.equal(short$relative_error, ref$relative_error)))
  expect_s3_class(ism(X, n_components = 2, max_iter_int = 5), "ism")
  expect_s3_class(ism(X, n_components = 2, use_fast_mult_rules = FALSE), "ism")
  expect_s3_class(ism(X, n_components = 2, update_embed = FALSE), "ism")
  expect_s3_class(ism(X, n_components = 2, use_randomized_svd = TRUE), "ism")
})

test_that("the embedding is returned", {
  skip_without_backend()
  X <- make_views()
  fit <- ism(X, n_components = 2)
  expect_equal(dim(fit$H_embed), c(2L, 2L))
  expect_equal(dim(fit$Q_embed), c(length(X), 2L))
  expect_equal(dim(fit$X_embed), c(60L, 2L, length(X)))
})

test_that("the convergence warning is off unless asked for", {
  skip_without_backend()
  X <- make_views()
  said <- function(...) reticulate::py_capture_output(
    ism(X, n_components = 2, max_iter = 2, ...))
  expect_no_match(said(), "Maximum number of iterations")
  expect_match(said(warn_convergence = TRUE), "Maximum number of iterations")
})

test_that("NA crosses to the backend as a plain NaN", {
  # R's NA is a signaling NaN; NumPy raises "invalid value" on arithmetic with
  # one, where a quiet NaN passes silently. Same fit either way, so the wrapper
  # converts and the backend stays quiet.
  skip_without_backend()
  X <- make_views()
  set.seed(2)
  X <- lapply(X, function(v) { v[sample(length(v), 20)] <- NA; v })
  out <- reticulate::py_capture_output(
    fit <- ism(X, n_components = 2, force_all_finite = FALSE))
  expect_no_match(out, "RuntimeWarning")
  expect_s3_class(fit, "ism")

  M <- X[[1]]
  out <- reticulate::py_capture_output(
    ntf(M, n_components = 2, force_all_finite = FALSE, robust = TRUE))
  expect_no_match(out, "RuntimeWarning")
})

test_that("shuffle reaches the inner fits of ism", {
  skip_without_backend()
  X <- make_views()
  f <- function(...) ism(X, n_components = 2, ...)$metascores
  expect_identical(f(random_state = 0), f(random_state = 7))
  expect_identical(f(shuffle = TRUE, random_state = 3), f(shuffle = TRUE, random_state = 3))
  expect_false(identical(f(shuffle = TRUE, random_state = 3), f(shuffle = TRUE, random_state = 4)))
})

