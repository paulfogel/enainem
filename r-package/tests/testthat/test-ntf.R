skip_without_backend <- function() {
  skip_if_not(enainem_available(), "enainem Python module not available")
}

test_that("ntf factorizes a three-way array", {
  skip_without_backend()
  set.seed(1)
  X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
  fit <- ntf(X, n_components = 2, random_state = 2)
  expect_s3_class(fit, "ntf")
  expect_length(fit$factors, 3L)
  expect_equal(vapply(fit$factors, nrow, integer(1)),
               c(mode1 = 20L, mode2 = 6L, mode3 = 4L))
})

test_that("ntf carries dimnames through", {
  skip_without_backend()
  set.seed(1)
  X <- array(rexp(10 * 3 * 2), dim = c(10, 3, 2),
             dimnames = list(subject = paste0("s", 1:10),
                             marker  = c("a", "b", "c"),
                             visit   = c("v1", "v2")))
  fit <- ntf(X, n_components = 2, random_state = 2)
  expect_named(fit$factors, c("subject", "marker", "visit"))
  expect_equal(rownames(fit$factors$marker), c("a", "b", "c"))
})

test_that("bad input is rejected before Python is touched", {
  expect_error(ntf(1:10, n_components = 2), "array or matrix")
  expect_error(ntf(array(-1, c(2, 2, 2)), n_components = 2), "non-negative")
})

test_that("missing values are refused unless asked for", {
  skip_without_backend()
  set.seed(4)
  X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
  X[2, 3, 1] <- NA
  expect_error(ntf(X, n_components = 2))
})

test_that("missing entries are fitted rather than imputed", {
  skip_without_backend()
  set.seed(5)
  A <- matrix(rexp(120 * 3), 120, 3)
  B <- matrix(rexp(25 * 3), 25, 3)
  X <- A %*% t(B)
  X <- X + matrix(runif(length(X)), nrow(X)) * 0.02 * mean(X)

  held <- matrix(runif(length(X)) < 0.2, nrow(X))
  Xn <- X
  Xn[held] <- NA

  fit <- ntf(Xn, n_components = 3, force_all_finite = FALSE, random_state = 0)
  fitted <- fit$factors[[1]] %*% t(fit$factors[[2]])

  # The hidden entries are recovered from the structure of the observed ones,
  # which is the whole point of excluding them from the loss rather than
  # filling them in.
  nrmse <- sqrt(mean((X[held] - fitted[held])^2)) / sd(X[held])
  expect_lt(nrmse, 0.1)
  expect_false(any(is.na(fitted)))
})

test_that("nndsvd ignores the seed and random does not", {
  skip_without_backend()
  set.seed(8)
  X <- array(rexp(60 * 10 * 3), dim = c(60, 10, 3))
  err <- function(...) ntf(X, n_components = 3, ...)$relative_error

  # The default initialization is built from the data, so reseeding changes
  # nothing. That is what makes "random" the one worth varying.
  expect_equal(err(random_state = 0), err(random_state = 999))
  expect_false(isTRUE(all.equal(err(init = "random", random_state = 0),
                                err(init = "random", random_state = 999))))
})

# ---------------------------------------------------------------------------
# Parity with the Python estimator: the arguments below exist on EnAInem and
# are passed through unchanged.

make_matrix <- function(n = 120, p = 25, k = 3, seed = 5) {
  set.seed(seed)
  X <- matrix(rexp(n * k), n, k) %*% t(matrix(rexp(p * k), p, k))
  X <- X + matrix(runif(length(X)), nrow(X)) * 0.02 * mean(X)
  dimnames(X) <- list(paste0("r", seq_len(n)), paste0("c", seq_len(p)))
  X
}

test_that("robust finds planted outliers and reports them", {
  skip_without_backend()
  X <- make_matrix()
  set.seed(11)
  bad <- sample(length(X), 40)
  Xc <- X
  Xc[bad] <- 12 * max(X)

  fit <- ntf(Xc, n_components = 3, robust = TRUE)
  expect_true(is.logical(fit$outliers))
  expect_equal(dim(fit$outliers), dim(X))
  expect_equal(dimnames(fit$outliers), dimnames(X))
  expect_true(all(fit$outliers[bad]))
  expect_equal(fit$used, !fit$outliers)

  # Scored on the entries that were never corrupted, the robust fit is far
  # closer than the plain one, which is the point of the flag.
  honest <- setdiff(seq_along(X), bad)
  err <- function(f) sqrt(mean((X[honest] - fitted(f)[honest])^2)) / sd(X[honest])
  expect_lt(err(fit), 0.05)
  expect_gt(err(ntf(Xc, n_components = 3)), 10 * err(fit))
})

test_that("robust arguments reach the backend", {
  skip_without_backend()
  X <- make_matrix()
  loose  <- ntf(X, n_components = 3, robust = TRUE)
  strict <- ntf(X, n_components = 3, robust = TRUE, target_polish_tau = 0.2)
  expect_gt(sum(strict$outliers), sum(loose$outliers))
  expect_s3_class(ntf(X, n_components = 3, robust = TRUE, n_restarts = 2), "ntf")
  fixed <- ntf(X, n_components = 3, robust = TRUE, adaptive_tau = FALSE)
  expect_equal(fixed$tau, 0.1)                # the default for a matrix
  low <- ntf(X, n_components = 3, robust = TRUE, adaptive_tau = FALSE,
             target_polish_tau = 0.01)
  expect_equal(low$tau, 0.01)
  expect_lt(sum(low$outliers), sum(fixed$outliers))
  expect_error(ntf(X, n_components = 3, robust = TRUE, target_polish_tau = 2),
               "target_polish_tau")
})

make_tensor <- function() {
  set.seed(5)
  A <- matrix(rexp(40 * 2), 40); B2 <- matrix(rexp(15 * 2), 15); C <- matrix(rexp(8 * 2), 8)
  X3 <- array(0, dim = c(40, 15, 8))
  for (r in 1:2) X3 <- X3 + outer(outer(A[, r], B2[, r]), C[, r])
  X3
}

test_that("the threshold default depends on the number of modes", {
  skip_without_backend()
  X3 <- make_tensor()
  fit3 <- ntf(X3, n_components = 2, robust = TRUE, adaptive_tau = FALSE)
  expect_equal(fit3$tau, 0.01)                # the default for three modes or more
  expect_equal(dim(fit3$outliers), dim(X3))
})

test_that("a robust tensor fit is checked on request only, and a cut refuses", {
  skip_without_backend()
  X3 <- make_tensor()
  expect_null(ntf(X3, n_components = 2, robust = TRUE)$holdout_error)
  seen <- ntf(X3, n_components = 2, robust = TRUE, holdout = TRUE)
  expect_true(is.numeric(seen$holdout_error))
  # a cut above the error on hidden entries accepts the fit, one below refuses it
  ok <- ntf(X3, n_components = 2, robust = TRUE, holdout = TRUE,
            holdout_cut = 10 * seen$holdout_error + 0.05)
  expect_s3_class(ok, "ntf")
  expect_error(ntf(X3, n_components = 2, robust = TRUE, holdout = TRUE,
                   holdout_cut = seen$holdout_error / 1000))
  # the cut applies to an ordinary fit alike
  expect_error(ntf(X3, n_components = 2, holdout = TRUE, holdout_cut = 1e-9))
  # and it requires holdout
  expect_error(ntf(X3, n_components = 2, holdout_cut = 0.05), "requires")
  expect_error(ntf(X3, n_components = 2, holdout = TRUE, holdout_cut = -1), "holdout_cut")
})

test_that("nndsvda is accepted, and robust ignores B", {
  skip_without_backend()
  X <- make_matrix()
  a <- ntf(X, n_components = 3, init = "nndsvda")
  expect_s3_class(a, "ntf")
  expect_identical(a$factors, ntf(X, n_components = 3, init = "nndsvda", random_state = 9)$factors)
  expect_s3_class(ntf(X, n_components = 3, init = "nndsvda", robust = TRUE), "ntf")
  B <- list(matrix(1, nrow(X), 3), matrix(1, ncol(X), 3))
  expect_warning(ntf(X, n_components = 3, robust = TRUE, B = B), "ignored")
})

test_that("a supplied B is the starting point, and update holds a mode fixed", {
  skip_without_backend()
  set.seed(8)
  X <- array(rexp(30 * 6 * 4), dim = c(30, 6, 4))
  ref <- ntf(X, n_components = 2)

  again <- ntf(X, n_components = 2, B = ref$factors)
  expect_equal(again$relative_error, ref$relative_error, tolerance = 1e-4)

  set.seed(9)
  B <- list(matrix(runif(30 * 2), 30, 2), NULL, NULL)
  held <- ntf(X, n_components = 2, B = B, update = c(FALSE, TRUE, TRUE))
  # Held up to scale: the backend renormalizes columns across modes, so the
  # directions of a fixed factor are kept and its column norms are not.
  unit <- function(m) sweep(m, 2, sqrt(colSums(m^2)), "/")
  expect_equal(unit(unname(held$factors[[1]])), unit(B[[1]]))

  expect_error(ntf(X, n_components = 2, B = list(B[[1]])), "one matrix per mode")
  expect_error(ntf(X, n_components = 2, update = c(TRUE, FALSE)), "one value per mode")
})

test_that("dim_order is a permutation of the modes, counted from 1", {
  skip_without_backend()
  set.seed(8)
  X <- array(rexp(30 * 6 * 4), dim = c(30, 6, 4))
  fit <- ntf(X, n_components = 2, dim_order = c(3, 1, 2))
  expect_equal(vapply(fit$factors, nrow, integer(1)),
               c(mode1 = 30L, mode2 = 6L, mode3 = 4L))
  expect_error(ntf(X, n_components = 2, dim_order = c(0, 1, 2)), "permutation")
  expect_s3_class(ntf(X, n_components = 2, use_randomized_svd = TRUE), "ntf")
})

test_that("fitted rebuilds the array with its dimnames", {
  skip_without_backend()
  set.seed(1)
  X <- array(rexp(10 * 3 * 2), dim = c(10, 3, 2),
             dimnames = list(subject = paste0("s", 1:10),
                             marker  = c("a", "b", "c"),
                             visit   = c("v1", "v2")))
  fit <- ntf(X, n_components = 2)
  Xhat <- fitted(fit)
  expect_equal(dim(Xhat), dim(X))
  expect_equal(dimnames(Xhat), dimnames(X))
  # The backend defines relative error as this ratio of norms.
  expect_equal(sqrt(sum((X - Xhat)^2)) / sqrt(sum(X^2)), fit$relative_error,
               tolerance = 1e-6)
  expect_true(is.numeric(fit$violation) && length(fit$violation) == 1L)
})

test_that("the convergence warning is off unless asked for", {
  skip_without_backend()
  set.seed(8)
  X <- array(rexp(30 * 6 * 4), dim = c(30, 6, 4))
  # Two iterations cannot converge, so the warning is due in both fits. The
  # backend prints its warnings, so they are read from its output.
  said <- function(...) reticulate::py_capture_output(
    ntf(X, n_components = 2, max_iter = 2, ...))
  expect_no_match(said(), "Maximum number of iterations")
  expect_match(said(warn_convergence = TRUE), "Maximum number of iterations")
})

test_that("a penalty on one mode makes that factor sparse, and holds", {
  skip_without_backend()
  set.seed(3)
  A <- matrix(rexp(30 * 3), 30, 3) * (matrix(runif(30 * 3), 30, 3) < 0.4)
  Bm <- matrix(rexp(20 * 3), 20, 3)
  C <- matrix(rexp(10 * 3), 10, 3)
  X <- array(0, c(30, 20, 10))
  for (r in 1:3) X <- X + outer(outer(A[, r], Bm[, r]), C[, r])
  X <- X + 0.02 * mean(X) * array(runif(length(X)), dim(X))

  plain  <- ntf(X, n_components = 3)
  sparse <- ntf(X, n_components = 3, alpha = c(0.01, 0, 0))
  zeros <- function(f) sum(f$factors[[1]] < 1e-12)
  expect_gt(zeros(sparse), zeros(plain) + 20)
  expect_lt(sparse$relative_error, 0.02)

  # The penalty does not fade when the fit is run for much longer.
  long <- ntf(X, n_components = 3, alpha = c(0.01, 0, 0), tol = 0, max_iter = 3000)
  expect_equal(zeros(long), zeros(sparse))

  # l1_ratio = 0 is a ridge penalty: it shrinks, and the fit pays for it.
  ridge <- ntf(X, n_components = 3, alpha = c(0.5, 0.5, 0.5), l1_ratio = 0)
  expect_gt(ridge$relative_error, plain$relative_error)

  expect_error(ntf(X, n_components = 3, alpha = c(0.1, 0.1)), "per mode")
  expect_error(ntf(X, n_components = 3, alpha = c(2, 0, 0)), "between 0 and 1")
})

test_that("shuffle makes the fit depend on the seed, reproducibly", {
  skip_without_backend()
  set.seed(8)
  X <- array(rexp(30 * 12 * 8), dim = c(30, 12, 8))
  f <- function(...) ntf(X, n_components = 4, ...)$factors[[1]]
  # Off, the default initialization leaves nothing to the seed.
  expect_identical(f(random_state = 0), f(random_state = 7))
  # On, the same seed repeats and another seed differs.
  expect_identical(f(shuffle = TRUE, random_state = 3), f(shuffle = TRUE, random_state = 3))
  expect_false(identical(f(shuffle = TRUE, random_state = 3), f(shuffle = TRUE, random_state = 4)))
})

test_that("holdout reports how hidden entries are predicted", {
  skip_without_backend()
  set.seed(4)
  W <- matrix(rexp(60 * 3), 60); H <- matrix(rexp(20 * 3), 20)
  X <- W %*% t(H) + 0.01 * matrix(runif(60 * 20), 60)
  expect_null(ntf(X, n_components = 3)$holdout_error)
  fit <- ntf(X, n_components = 3, holdout = TRUE)
  expect_lt(fit$holdout_error, 0.05)
  low <- ntf(X, n_components = 1, holdout = 0.2)
  expect_gt(low$holdout_error, 10 * fit$holdout_error)
  expect_error(ntf(X, n_components = 3, holdout = 0.7), "holdout")
  expect_error(ntf(X, n_components = 3, holdout = "yes"), "holdout")
  # a robust matrix fit is held out on request only
  expect_null(ntf(X, n_components = 3, robust = TRUE)$holdout_error)
  expect_lt(ntf(X, n_components = 3, robust = TRUE, holdout = TRUE)$holdout_error, 0.05)
})
