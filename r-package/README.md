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

`install_enainem()` writes to your filesystem, so it is never run automatically. It installs `enainem` (>= 2.5.0) from PyPI into the Python environment [reticulate](https://rstudio.github.io/reticulate/) manages.

If `enainem` is already installed for some Python on your machine, you can skip the second step: the package searches the interpreters on your `PATH` and binds to the first that has it. To see what it chose:

```r
enainem_backend()
#> $python  [1] "/usr/local/bin/python3"
#> $version [1] "2.5.0"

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
str(fit$factors)       # one matrix per mode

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

## Outlier resistance

`ntf()` on a matrix can fit without the outliers (Target Polish). Outlying
entries are detected, masked, and the factors come from a refit on the entries
that remain.

```r
fit <- ntf(X, n_components = 3, robust = TRUE)
fit
which(fit$outliers, arr.ind = TRUE)   # the entries that were rejected
```

`fit$outliers` and `fit$used` are logical matrices shaped like `X`, and
`fit$relative_error` is computed over the kept entries. `target_polish_tau`
sets the detection threshold, by default 0.1 for a matrix and 0.01 for an
array of three modes or more, and `n_restarts` the number of refits. With
`adaptive_tau = TRUE`, the default, the threshold is raised when the rejected
entries concentrate onto whole rows or columns, and `fit$tau` is the
threshold used. A fit whose every refit runs away from the data stops with an
error instead of returning factors. On a sparse array of three modes or
more, some fits are poor without any sign of it: check them with
`holdout = TRUE` and a `holdout_cut` (next section). `init` sets the start of
the refit; `"nndsvda"` suits dense data such as images. The flag
is not a free default: on data with no outliers it still removes entries and
costs accuracy, so look at `fit$outliers` before trusting a fit. It is
not available for `ism()`. The main README describes
its limits.

## Held-out validation

`holdout = TRUE` hides 10% of the observed entries, fits the rest, and returns in `fit$holdout_error` the relative error on the hidden entries; the fit then continues on all entries. A number in (0, 0.5] hides that share. The error on hidden entries does not keep falling as components are added, which makes it a criterion for choosing `n_components`:

```r
sapply(1:7, function(k) ntf(X, n_components = k, holdout = TRUE)$holdout_error)
```

It is reported and nothing is refused on it, unless `holdout_cut` is given: a fit whose error on the hidden entries exceeds the cut is tried on a second random draw, and the call stops with an error if that fails too. The cut depends on the data; fit once without it and set it somewhat above the `holdout_error` obtained. Expect a fit with entries held out to take several times longer than the regular one.

## Regularization

`ntf()` can penalize the factors mode by mode. `alpha` takes one value per mode, between 0 and 1, zero leaving a mode alone; `l1_ratio = 1`, the default, gives an L1 penalty, which makes the penalized factors sparse, and `l1_ratio = 0` an L2 penalty.

```r
# sparse factor wanted on the first mode only
fit <- ntf(X, n_components = 3, alpha = c(0.01, 0, 0))
colSums(fit$factors[[1]] == 0)
```

A penalty on some modes only is supported and holds: the backend keeps the columns of the unpenalized factors at a fixed length, without which the penalty would fade as the fit iterates. `alpha` is a tuning constant to scan; the main README shows what a scan looks like. Not available for `ism()`.

## Warnings from the backend

A fit that stops at `max_iter` without reaching `tol` is not reported by
default, because one `ism()` fit runs many inner fits that stop there by
design. Pass `warn_convergence = TRUE` to either function to be told, or
compare `fit$n_iter` with `max_iter`. The backend prints its warnings as plain
lines of output; they are not R warnings.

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
| `res["violation"]` | `fit$violation` (`ntf()` only) |
| `res["H_embed"]`, `res["Q_embed"]`, `res["X_embed"]` | `fit$H_embed`, `fit$Q_embed`, `fit$X_embed` (`ism()` only) |
| `model.outliers_`, `model.used_` | `fit$outliers`, `fit$used` (robust fits) |
| `model.generate_tensor(res["factors"])` | `fitted(fit)` (`ntf()` only) |
| `res["B"][0]`, `res["B"][1]` | no equivalent; use the names above |

`loadings` means one thing throughout: the per-view mappings `ism()` returns. The mode factor matrices of `ntf()` are `factors`, which the PARAFAC literature often calls loadings -- named apart here so the two functions can be read side by side.

The arguments carry the same names as in Python. Those of the `EnAInem`
constructor and those of `fit_transform` (`B`, `update`) are all arguments of
the one R function. Three things to know:

- `dim_order` is counted from 1 in R, as R counts dimensions, and is an
  argument of `ntf()` only: the backend rejects it for a multi-view fit.
- `robust`, `holdout`, `holdout_cut`, `target_polish_tau`, `adaptive_tau` and `n_restarts` are arguments of `ntf()`
  only. The backend does not apply outlier resistance to ISM.
- `alpha` and `l1_ratio`, the regularization arguments of `fit_transform`,
  are arguments of `ntf()` only. The backend ignores them for a multi-view
  fit.

Porting a script from Python, `fit$B` is the one that catches people out:
there is no such element here, and `fit$B[[1]]` returns `NULL` rather than an
error. R also labels the results from the input dimnames, so
`rownames(fit$metascores)` gives the observation names.

## Reproducibility

Fits are deterministic by default. The initialization is built from the data rather than drawn at random, and the backend gives its internal SVD a fixed seed, so changing `random_state` does not change the result.

That matters for stability analysis: reseeding alone will not explore alternative solutions. Four things will: `init = "random"`, a supplied `B`, resampling the rows, and `shuffle = TRUE`, which keeps the starting point and varies the order in which the solver visits the components.

```r
fit <- ism(X, n_components = 3, init = "random", random_state = 7)
```

`init = "random"` starts from random values, so refitting across `random_state` values and keeping the best becomes a search. For `ism()` only the preliminary NMF on the concatenated views is randomized, so a difference between two fits is attributable to the starting point alone. Resampling the rows probes stability against the sample rather than against the optimizer. Supplying `B` to `ism()` starts the fit from a chosen point.

## Relationship to the Python package

This package is a thin wrapper. It converts R arrays to the layout the backend expects, coerces integer arguments, attaches dimnames to the results, and provides `print` and `summary` methods. All the numerical work happens in Python.

The two carry the same first two version numbers: R x.y works with Python x.y, and the third number is free on each side. If the Python module is older than the R package needs, the first call says so and points to `install_enainem()`.

Both live in this repository, so a numerical problem and an R-level one go to the same issue tracker; say which side you are on and the version of each.

Once the package reaches CRAN, `install.packages("enainem")` replaces the `install_github` line above and the directory layout stops mattering to users.

## License

MIT. See [LICENSE](LICENSE).
