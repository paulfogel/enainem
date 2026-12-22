skip_without_backend <- function() {
  skip_if_not(enainem_available(), "enainem Python module not available")
}

test_that("ntf factorizes a three-way array", {
  skip_without_backend()
  set.seed(1)
  X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
  fit <- ntf(X, n_components = 2, random_state = 2)
  expect_s3_class(fit, "ntf")
  expect_length(fit$loadings, 3L)
  expect_equal(vapply(fit$loadings, nrow, integer(1)),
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
  expect_named(fit$loadings, c("subject", "marker", "visit"))
  expect_equal(rownames(fit$loadings$marker), c("a", "b", "c"))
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
  fitted <- fit$loadings[[1]] %*% t(fit$loadings[[2]])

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
