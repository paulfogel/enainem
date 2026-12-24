## Module binding, backend discovery, and installation helper.
##
## The Python module is bound lazily: reticulate's delay_load means loading
## this package never starts Python, which is what lets the package install
## and its help pages build on a machine that has no Python at all.

enainem_py <- NULL

## Cache of what discovery decided, so the probing below runs at most once
## per session.
.state <- new.env(parent = emptyenv())

.onLoad <- function(libname, pkgname) {
  # Discovery runs here, not on first use, because anything that touches
  # reticulate first -- a py_run_string() to silence warnings, say -- starts
  # Python and pins the interpreter before we get a say. Doing it at load time
  # makes the result independent of call order.
  #
  # It costs one short subprocess per candidate and is skipped entirely when
  # RETICULATE_PYTHON is already set or Python is already running. Failure is
  # not fatal: enainem_available() reports it and require_backend() explains it.
  try(discover_backend(deep = FALSE), silent = TRUE)
  enainem_py <<- reticulate::import("enainem", delay_load = TRUE)
}

## ---------------------------------------------------------------- discovery

## Ask an interpreter, in a separate process, whether it has the backend.
##
## A subprocess rather than reticulate, because reticulate can bind to exactly
## one interpreter per session: probing through it would commit us to the first
## candidate, wrong or not. Running the code from a file rather than with -c
## avoids shell-quoting differences between Windows and Unix.
has_backend <- function(python) {
  if (!nzchar(python)) return(FALSE)
  script <- tempfile(fileext = ".py")
  on.exit(unlink(script), add = TRUE)
  # find_spec locates the module without executing it. Importing instead would
  # pull in numpy, scipy and scikit-learn -- about a second per candidate, paid
  # at every library() call. A namespace package (origin None) is rejected: a
  # bare directory named 'enainem' is importable and is not the backend.
  writeLines(c("import sys, importlib.util",
               "spec = importlib.util.find_spec('enainem')",
               "sys.exit(0 if spec is not None and spec.origin is not None else 1)"),
             script)
  status <- tryCatch(
    suppressWarnings(system2(python, script, stdout = FALSE, stderr = FALSE)),
    error = function(e) 1L)
  identical(as.integer(status), 0L)
}

## Interpreters worth asking.
##
## deep = FALSE is what runs at load time: environment variable and PATH only,
## which is two cheap subprocesses at worst. py_discover_config() is consulted
## only when those fail, because it is slow and is itself where the Poetry
## false positive originates.
python_candidates <- function(deep = TRUE) {
  cands <- Sys.getenv("RETICULATE_PYTHON", "")
  for (nm in c("python3", "python"))
    cands <- c(cands, unname(Sys.which(nm)))
  if (deep) {
    cfg <- tryCatch(suppressWarnings(reticulate::py_discover_config()),
                    error = function(e) NULL)
    if (!is.null(cfg)) cands <- c(cands, cfg$python, cfg$python_versions)
  }
  unique(cands[nzchar(cands)])
}

## Find an interpreter that has the backend and bind reticulate to it.
##
## Setting RETICULATE_PYTHON rather than calling use_python() is deliberate: it
## takes precedence over reticulate's project discovery, which otherwise sees a
## pyproject.toml in the working directory, concludes the project is managed by
## Poetry, and refuses to proceed when the poetry command is absent. That
## affects anyone running R from inside this repository, since the Python
## package's own pyproject.toml sits at its root.
discover_backend <- function(deep = TRUE) {
  if (!is.null(.state$python)) return(.state$python)

  # An explicit choice is honored without probing.
  rp <- Sys.getenv("RETICULATE_PYTHON", "")
  if (nzchar(rp)) {
    .state$python <- rp
    return(rp)
  }

  # If Python is already running the choice has been made for us, and
  # reticulate cannot be rebound. Verify rather than assume: a running
  # interpreter without the backend is not a backend, and reporting it as one
  # is worse than reporting none.
  if (isTRUE(tryCatch(reticulate::py_available(initialize = FALSE),
                      error = function(e) FALSE))) {
    running <- tryCatch(reticulate::py_config()$python, error = function(e) "")
    if (nzchar(running) && has_backend(running)) {
      .state$python <- running
      return(running)
    }
    return(NULL)
  }

  for (py in python_candidates(deep = deep)) {
    if (has_backend(py)) {
      py <- tidy_path(py)
      Sys.setenv(RETICULATE_PYTHON = py)
      .state$python <- py
      return(py)
    }
  }
  NULL
}

## Expand an MS-DOS 8.3 short path such as PYTHON~1 to its real name.
##
## Windows only, deliberately. Sys.which() returns short names there, which are
## unreadable and stop resolving on volumes where 8.3 generation is disabled.
## On Unix the same call would resolve symlinks, and a virtualenv's python is
## usually a symlink to the base interpreter -- following it would bind to the
## system Python and lose the environment's packages, which is precisely the
## case this discovery exists to support.
tidy_path <- function(path) {
  if (.Platform$OS.type != "windows") return(path)
  out <- tryCatch(normalizePath(path, winslash = "\\", mustWork = FALSE),
                  error = function(e) path)
  if (nzchar(out)) out else path
}

#' Which Python backend is in use
#'
#' Reports the interpreter this package has bound to and the version of the
#' \code{enainem} Python module it provides. Useful when a fit behaves
#' unexpectedly and you want to know which installation produced it.
#'
#' @return A list with elements \code{python} and \code{version}, or
#'   \code{NULL} if no backend was found.
#' @examples
#' enainem_backend()
#' @export
enainem_backend <- function() {
  py <- discover_backend()
  if (is.null(py)) return(NULL)
  # The version is read from the module rather than from installed metadata,
  # which can be stale for an editable install. This starts Python, which is
  # why it is not done during discovery.
  v <- tryCatch(
    as.character(reticulate::py_get_attr(reticulate::import("enainem"),
                                         "__version__")),
    error = function(e) NA_character_)
  # No readable version means the module is not really there: report nothing
  # rather than an interpreter that cannot serve.
  if (length(v) != 1L || is.na(v) || !nzchar(v)) return(NULL)
  list(python = py, version = v)
}

## ------------------------------------------------------------ availability

#' Is the Python backend available?
#'
#' Reports whether the \code{enainem} Python module can be loaded. Candidate
#' interpreters are searched automatically, so this usually succeeds without
#' any configuration provided \code{enainem} is installed for some Python on
#' the system. Every modeling function in this package needs it.
#'
#' @return A single logical value.
#' @seealso \code{\link{install_enainem}} to install the module,
#'   \code{\link{enainem_backend}} to see which interpreter was chosen.
#' @examples
#' enainem_available()
#' @export
enainem_available <- function() {
  # The thorough search must come first. Anything that asks reticulate a
  # question starts Python and fixes the interpreter, after which no amount of
  # searching can change it -- so a retry after a failed py_module_available()
  # would come too late.
  if (is.null(.state$python)) {
    .state$python <- NULL
    if (is.null(discover_backend(deep = TRUE))) return(FALSE)
  }
  if (!isTRUE(tryCatch(reticulate::py_module_available("enainem"),
                       error = function(e) FALSE))) return(FALSE)
  # Checking the module name alone is not enough. This R package installs
  # into a directory also called 'enainem', and a directory with no
  # __init__.py is importable as a Python namespace package, so a Python
  # process whose working directory sits beside the installed R package --
  # which is exactly where R CMD check runs -- imports the R package instead
  # of the backend and reports it as available. Looking for the class the
  # package actually needs tells the two apart.
  isTRUE(tryCatch({
    mod <- reticulate::import("enainem", delay_load = FALSE)
    reticulate::py_has_attr(mod, "EnAInem")
  }, error = function(e) FALSE))
}

#' Install the Python backend
#'
#' Installs the \code{enainem} Python module into a Python environment that
#' \pkg{reticulate} can see. This writes to the user's filesystem, so it is
#' never run automatically: call it once, yourself, after installing this
#' package.
#'
#' @param envname Name of the target environment. The default, \code{NULL},
#'   installs into \pkg{reticulate}'s default environment.
#' @param method Passed to \code{\link[reticulate]{py_install}}; one of
#'   \code{"auto"}, \code{"virtualenv"} or \code{"conda"}.
#' @param ... Further arguments for \code{\link[reticulate]{py_install}}.
#'
#' @return \code{NULL}, invisibly. Called for its side effect.
#' @examples
#' \dontrun{
#' install_enainem()
#' }
#' @export
install_enainem <- function(envname = NULL, method = "auto", ...) {
  reticulate::py_install("enainem>=2.2.1", envname = envname,
                         method = method, ...)
  .state$python <- NULL   # discovery must run again against the new install
  .state$version_ok <- NULL
  invisible(NULL)
}

## The R package carries the version of the Python package it goes with: R x.y
## needs Python x.y or later. An older backend lacks arguments this package
## passes, and would fail with an obscure "unexpected keyword argument".
backend_too_old <- function(backend, package = utils::packageVersion("enainem")) {
  b <- tryCatch(numeric_version(backend), error = function(e) NULL)
  if (is.null(b) || length(unlist(b)) < 2L) return(FALSE)
  b[1, 1:2] < numeric_version(package)[1, 1:2]
}

require_backend <- function() {
  if (enainem_available()) {
    if (is.null(.state$version_ok)) {
      v <- enainem_backend()$version
      if (isTRUE(backend_too_old(v))) {
        need <- paste(unlist(utils::packageVersion("enainem"))[1:2], collapse = ".")
        stop("The Python module enainem is at version ", v, ", and this R ",
             "package needs ", need, " or later.\n\n",
             "Update it with:    install_enainem()", call. = FALSE)
      }
      .state$version_ok <- TRUE
    }
    return(invisible(TRUE))
  }

  tried <- python_candidates()
  msg <- paste0(
    "The 'enainem' Python module was not found.\n\n",
    "Install it once with:    install_enainem()\n\n")

  if (length(tried))
    msg <- paste0(msg, "Interpreters searched:\n",
                  paste0("  ", tried, collapse = "\n"), "\n\n")

  # A directory named 'enainem' in the working directory shadows the module:
  # Python puts the working directory on its path, and a directory without an
  # __init__.py imports as an empty namespace package. The backend may be
  # perfectly well installed and still be unreachable from here.
  if (dir.exists("enainem") && !file.exists(file.path("enainem", "__init__.py")))
    msg <- paste0(
      msg,
      "Note: the working directory contains a directory named 'enainem'.\n",
      "Python imports that in preference to the installed module, and finds\n",
      "nothing in it. Running R from anywhere else avoids this.\n\n")

  if (file.exists("pyproject.toml"))
    msg <- paste0(
      msg,
      "Note: there is a pyproject.toml in the working directory. reticulate\n",
      "reads that as a Poetry project and will refuse to look further if the\n",
      "poetry command is absent. Running R from another directory avoids it.\n\n")

  msg <- paste0(
    msg,
    "To use a specific Python instead, give its path before loading:\n",
    "  Sys.setenv(RETICULATE_PYTHON = \"/path/to/python\")")

  stop(msg, call. = FALSE)
}
