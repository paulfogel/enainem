# enainem, the R interface

An R interface to [enAInem](https://github.com/paulfogel/enainem), whose Python
sources sit beside this directory in the same repository: non-negative tensor factorization, and the Integrated Sources Model (ISM) for multi-view data.

ISM factorizes several views that share one mode into a common set of metascores and one loading matrix per view, separating structure that the views share from structure specific to each. The method is described in Fogel, Geissler, Augé, Boldina and Luta (2024), [doi:10.36922/aih.3427](https://doi.org/10.36922/aih.3427).

## Installation

The R package wraps a Python backend, so there are two steps.

```r
# install.packages("remotes")
remotes::install_github("paulfogel/enainem", subdir = "r-package")

library(enainem)
install_enainem()      # installs the Python module, once
```

`install_enainem()` writes to your filesystem, so it is never run automatically. It installs `enainem` (>= 2.0.1) from PyPI into the Python environment [reticulate](https://rstudio.github.io/reticulate/) manages.

If `enainem` is already installed for some Python on your machine, you can skip the second step: the package searches the interpreters on your `PATH` and binds to the first that has it. To see what it chose:

```r
enainem_backend()
#> $python  [1] "/usr/local/bin/python3"
#> $version [1] "2.0.1"

enainem_available()
#> [1] TRUE
```

To override the choice, set the path before loading the package:

```r
Sys.setenv(RETICULATE_PYTHON = "/path/to/python")
library(enainem)
```

Requires Python 3.10 or later.

### If the backend is not found

The error message lists the interpreters that were searched and what to do. One case is worth knowing in advance: if the working directory contains a `pyproject.toml`, reticulate reads it as a [Poetry](https://python-poetry.org/) project and stops there when the `poetry` command is absent, whatever the file actually says. This package works around it, but other reticulate code in the same session may not. Running R from another directory avoids it.

## Usage

Two functions. `ntf()` takes one array of any order; `ism()` takes a list of matrices sharing their rows.

```r
library(enainem)

# One three-way array
X <- array(rexp(20 * 6 * 4), dim = c(20, 6, 4))
fit <- ntf(X, n_components = 2)
fit
str(fit$loadings)      # one matrix per mode

# Two views sharing their rows
shared <- matrix(rexp(60 * 2), 60, 2)
mk <- function(p, nms) {
  m <- shared %*% matrix(rexp(2 * p), 2, p) + matrix(runif(60 * p), 60, p) * 0.1
  dimnames(m) <- list(paste0("row", 1:60), nms)
  m
}
X <- list(male   = mk(4, c("lung", "liver", "stomach", "prostate")),
          female = mk(4, c("lung", "liver", "stomach", "ovary")))

fit <- ism(X, n_components = 2)
fit
round(fit$metascores, 2)      # shared, rows by components
round(fit$loadings$male, 2)   # per view, columns by components
```

Dimnames are carried through: row names of the first view label the metascores, and each view's column names label its loadings.

## Missing values

Entries marked `NA` are supported and are **excluded from the loss rather than imputed** — the fit uses the observed entries alone, and the factors are never asked to explain a value that was not measured. Opt in with `force_all_finite = FALSE`.

```r
X[sample(length(X), 100)] <- NA
fit <- ntf(X, n_components = 2, force_all_finite = FALSE)
```

For `ism()`, scattered missing values are handled throughout. A row with *no* observed value in some view is refused with an error naming the view: a view that is wholly missing for an observation has nothing to contribute to it, so dropping the row or the view is the honest fix.

## Coming from the Python package

The R interface returns a named list, and names the factors rather than
nesting them under `B`. From enainem 2.1.0 the Python side offers the same
names, so the two read alike.

| Python | R |
|---|---|
| `res["factors"]` | `fit$factors` (ISM: the shared-mode list; NTF: one per mode) |
| `res["metascores"]` | `fit$metascores`, the same object as `fit$factors[[1]]` |
| `res["loadings"]` | `fit$loadings` (a list, named by view) |
| `res["hhii"]` | `fit$hhii` |
| `res["relative_error"]` | `fit$relative_error` |
| `res["n_iter"]` | `fit$n_iter` |
| `res["B"][0]`, `res["B"][1]` | no equivalent; use the names above |

`loadings` means one thing throughout: the per-view mappings `ism()` returns. The mode factor matrices of `ntf()` are `factors`, which the PARAFAC literature often calls loadings -- named apart here so the two functions can be read side by side.

Porting a script from Python, `fit$B` is the one that catches people out:
there is no such element here, and `fit$B[[1]]` returns `NULL` rather than an
error. R also labels the results from the input dimnames, so
`rownames(fit$metascores)` gives the observation names.

## Reproducibility

Fits are deterministic by default. The initialization is built from the data rather than drawn at random, and the backend gives its internal SVD a fixed seed, so changing `random_state` does not change the result.

That matters for stability analysis: reseeding alone will not explore alternative solutions. Three things will.

```r
fit <- ism(X, n_components = 3, init = "random", random_state = 7)
```

`init = "random"` starts from random values, so refitting across `random_state` values and keeping the best becomes a search. For `ism()` only the preliminary NMF on the concatenated views is randomized, so a difference between two fits is attributable to the starting point alone. Resampling the rows probes stability against the sample rather than against the optimizer. Supplying `B` to `ism()` starts the fit from a chosen point.

## Relationship to the Python package

This package is a thin wrapper. It converts R arrays to the layout the backend expects, coerces integer arguments, attaches dimnames to the results, and provides `print` and `summary` methods. All the numerical work happens in Python.

Both live in this repository, so a numerical problem and an R-level one go to the same issue tracker; say which side you are on and the version of each.

Once the package reaches CRAN, `install.packages("enainem")` replaces the `install_github` line above and the directory layout stops mattering to users.

## License

MIT. See [LICENSE](LICENSE).
