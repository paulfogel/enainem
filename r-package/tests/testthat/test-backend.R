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
