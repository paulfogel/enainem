test_that("the backend is discovered and reported", {
  skip_if_not(enainem_available())
  b <- enainem_backend()
  expect_type(b, "list")
  expect_true(nzchar(b$python))
  expect_match(b$version, "^[0-9]+[.][0-9]+")
})

test_that("a missing backend produces an actionable message", {
  # Force the failure path without disturbing the real backend.
  orig <- enainem::enainem_available
  on.exit(assignInNamespace("enainem_available", orig, ns = "enainem"))
  assignInNamespace("enainem_available", function() FALSE, ns = "enainem")

  msg <- tryCatch(enainem:::require_backend(), error = conditionMessage)
  expect_match(msg, "install_enainem\\(\\)")
  expect_match(msg, "Interpreters searched")
  expect_match(msg, "RETICULATE_PYTHON")
})

test_that("a backend older than the R package is recognized", {
  # R x.y needs Python x.y or later; the third number is free on each side.
  old <- enainem:::backend_too_old
  expect_true(old("2.1.0", "2.2.0"))
  expect_true(old("1.3.5", "2.2.0"))
  expect_false(old("2.2.0", "2.2.0"))
  expect_false(old("2.2.1", "2.2.0"))
  expect_false(old("2.3.0", "2.2.5"))
  expect_false(old("3.0.0", "2.2.0"))
  # A version string that cannot be parsed is not grounds for refusing.
  expect_false(old("2.2.1.dev0+local", "2.2.0"))
  expect_false(old("unknown", "2.2.0"))
})

