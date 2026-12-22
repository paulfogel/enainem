## Module binding and installation helper.
##
## The Python module is bound lazily: reticulate's delay_load means loading
## this package never starts Python, which is what lets the package install
## and its help pages build on a machine that has no Python at all.

enainem_py <- NULL

.onLoad <- function(libname, pkgname) {
  enainem_py <<- reticulate::import("enainem", delay_load = TRUE)
}

#' Is the Python backend available?
#'
#' Reports whether the \code{enainem} Python module can be loaded in the
#' Python installation \pkg{reticulate} is configured to use. Every modeling
#' function in this package needs it.
#'
#' @return A single logical value.
#' @seealso \code{\link{install_enainem}} to install the module.
#' @examples
#' enainem_available()
#' @export
enainem_available <- function() {
  if (!reticulate::py_module_available("enainem")) return(FALSE)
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
  reticulate::py_install("enainem>=2.0.1", envname = envname,
                         method = method, ...)
  invisible(NULL)
}

require_backend <- function() {
  if (!enainem_available()) {
    stop("The 'enainem' Python module is not available. ",
         "Run install_enainem() once to install it, or point reticulate at a ",
         "Python environment that already has it with reticulate::use_python().",
         call. = FALSE)
  }
  invisible(TRUE)
}
