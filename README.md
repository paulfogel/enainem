# enAInem

**enAInem** (pronounced /ɪˈneɪnəm/) decomposes non-negative multiway arrays and multi-view data into rank-1 non-negative tensors.

## Motivation

In machine learning, multi-view data refers to datasets comprising multiple distinct attribute sets ("views") for the same set of observations. When these views share the same attributes but are observed in different contexts, the data can be represented as a tensor. **enAInem** performs tensor decomposition by Non-Negative Tensor Factorization (NTF), and integrates heterogeneous multi-view data into a shared latent space through the *Integrated Sources Model* (ISM).

The method is described in Fogel, Geissler, Augé, Boldina and Luta (2024), [doi:10.36922/aih.3427](https://doi.org/10.36922/aih.3427).

<img src="https://raw.githubusercontent.com/paulfogel/enainem/main/figs/enainem_workflow.png" alt="What enAInem provides" width="500">

## Installation

```bash
pip install .
```

Development tools, including the test suite:

```bash
pip install .[dev]
```

Requires Python 3.10 or later, with NumPy, SciPy and scikit-learn. The scikit-learn requirement is capped below 2.0: enAInem builds on several of its internals, so a new major version is assumed incompatible until tested.

## Usage

The API follows `scikit-learn` conventions. Create an instance, then call `fit_transform`; the input type routes the call, a multiway array to NTF and a list of views to ISM.

```python
from enainem import EnAInem

model = EnAInem(n_components=n_components)
res = model.fit_transform(X)

print(f"relative_error = {res['relative_error']:.4f}")
```

### What a fit returns

`res` is a dictionary. From 2.1.0 the factors carry names saying what they
are, and the fit also leaves them on the estimator with a trailing underscore,
as `scikit-learn` does.

| ISM | NTF | meaning |
|---|---|---|
| `res["factors"]` | `res["factors"]` | list of factor matrices: one per shared mode for ISM, one per mode for NTF |
| `res["metascores"]` | — | the shared mode, one row per observation; alias for `res["factors"][0]` |
| `res["loadings"]` | — | list of per-view mappings |
| `res["hhii"]` | — | effective number of loaded columns per component |
| `res["relative_error"]` | `res["relative_error"]` | reconstruction error |
| `res["n_iter"]` | `res["n_iter"]` | iterations run |

```python
model.metascores_        # same objects, on the estimator
model.loadings_
model.relative_error_
```

`res["B"]` predates these names and still works: it is the list of factors for
NTF and `[metascores, loadings]` for ISM. Nothing was removed and the aliases
are the same objects, not copies. New code reads better with the names.

## Initialization

A non-negative factorization is non-convex, so where it starts matters. NNDSVD
(Boutsidis and Gallopoulos, 2008) replaces a random start with one built from a
truncated SVD, and is enAInem's default (`init="nndsvd"`). It is defined for
matrices only; enAInem generalizes it to tensors of any order.

<img src="https://raw.githubusercontent.com/paulfogel/enainem/main/figs/nndsvd.png" alt="Tensor-aware NNDSVD initialization" width="300">

The tensor is first unfolded along its largest mode and ordinary NNDSVD applied
to that matrix, which yields the factor for that mode directly. The remaining
modes are then unravelled one at a time: each component's column of the second
factor is reshaped and reduced by a rank-1 SVD, splitting off the next mode and
leaving the rest to be unravelled in turn. Modes are taken in decreasing size
by default, which `dim_order` overrides.

The starting point therefore comes from the data rather than from a random
draw, and it is deterministic: the iterative SVD underneath is given a fixed
seed of its own rather than the estimator's `random_state`, so changing seeds
does not move the initialization. With the default settings a fit reproduces
exactly, whatever `random_state` is set to.

### Multi-start

`init="random"` starts from random values instead, so that refitting across
`random_state` and keeping the best becomes a way to search. In ISM this seeds
the preliminary NMF on the concatenated views and nothing else; the integration
and straightening that follow always start from the data-driven initialization,
so a difference between two fits is attributable to the starting point alone
rather than to several randomized stages at once.

It is worth doing. On a synthetic rank-5 problem with three views, a random
start beat the default in 6 of 8 seeds, 0.235 against 0.253; the worst seed
reached 0.419. The default is not the best optimum, but a single random fit is
a gamble, so the value is in best-of-N rather than in one draw.

### Order of the components

The solver updates the components of a mode one after the other, in a fixed
order, and the solution it reaches can depend on that order. `shuffle=True`
visits them in a random order instead, redrawn at every sweep, as
scikit-learn's NMF does under the same name. The starting point stays the
data-driven one, so refitting over `random_state` then varies the order alone:

```python
fits = [EnAInem(n_components=4, shuffle=True, random_state=s).fit_transform(X)
        for s in range(5)]
```

Components that come back whatever the order are the ones the data determines;
those that change are the ones to be careful with. Off by default, where the
fit is deterministic.


## Missing values

Entries marked `NaN` are supported, and are **excluded from the loss rather than imputed**: the factorization minimizes

```
|| M * (X - [[B_0, ..., B_n]]) ||_F^2
```

over the observed entries, with `M` the observed-value indicator. Nothing is filled in, and the factors are never asked to explain a value that was not measured.

```python
model = EnAInem(n_components=4, force_all_finite=False)
res = model.fit_transform(X_with_nans)
```

`force_all_finite` defaults to `True`, so missing values must be opted into. The reported `relative_error` is computed over observed entries only.

The implementation is a weighted variant of fast-HALS. Under a mask the normal equations no longer factor through the Gram matrix, since the curvature seen by each row depends on which of its entries were observed; the row-dependent denominator is the only change to the update. Two equivalent formulations are used, a correction summed over missing entries when few are missing and an explicit masked residual when many are, dispatched on the missing fraction. Complete data takes the unweighted path and is unaffected.

**ISM refuses a wholly missing view.** Scattered missingness is handled throughout. A row with *no* observed value in some view is rejected with an error naming the view and the rows, rather than fitted: the embedding step has no notion of a mask, so such a row would be driven to zero, the tensor would then read the zeros as measured, and that view's contribution would collapse — producing a fit worse than mean-filling while reporting a plausible error. A view that is wholly missing for an observation has nothing to contribute to it, so drop the rows or drop the view.

NTF is more permissive: an entirely unobserved slice there leaves only that factor row undetermined, which is a warning rather than an error.

## Regularization

A matrix or tensor fit can be penalized mode by mode, to make chosen factors sparse or to shrink them. `alpha` takes one value per mode, between 0 and 1, and zero leaves a mode alone. `l1_ratio` sets the kind of penalty: 1, the default, is L1 and makes the penalized factors sparse; 0 is L2; between, a mix.

```python
# three-way tensor: sparse factor wanted on the first mode only
res = EnAInem(n_components=3).fit_transform(X, alpha=[0.01, 0, 0])
```

The penalty on a mode is scaled by the product of the sizes of the other modes, as scikit-learn scales the penalty on W by the number of columns, so one value of `alpha` means the same strength on every mode whatever its size.

**A penalty on some modes only holds.** A factorization has a free scale: shrink one factor, grow another, and the fit is unchanged. Left alone, that lets a penalized factor shrink until its penalty costs nothing. When only some modes are penalized, the columns of the others are therefore held at a fixed length, and the fit stops on the change of its factors rather than on the projected gradient. Nothing changes for a fit without `alpha`.

`alpha` is a tuning constant and has to be scanned. On a 30 x 20 x 10 tensor of rank 3 whose first factor has 53 zeros among 90 entries, with L1 on that mode alone:

| `alpha` | relative error | zeros found | of which true |
|---|---|---|---|
| 0 | 0.0030 | 1 | 1 |
| 0.003 | 0.0032 | 13 | 13 |
| 0.01 | 0.0040 | 53 | 53 |
| 0.03 | 0.0068 | 53 | 53 |
| 0.1 | 0.0200 | 54 | 53 |
| 0.3 | 0.0512 | 61 | 53 |

Missing values and `robust=True` can be combined with a penalty. A penalty on every mode is well posed but converges slowly, so allow more iterations. `alpha` has no effect on ISM. The measurement is `experiments/regularization/partial_penalty.py`, and the reasoning is under "Partial penalties" in `experiments/robust_polish/DECISIONS.md`.

## Restricting view mappings

`H_mask` restricts each view's mapping to attributes of interest, as a list of 0/1 arrays, one per view, each shaped `(n_attributes_in_view, n_components)`. Zeros mark attributes that a component may not load on. The mask is re-applied after the components are mixed during straightening, so the zeros hold for the whole fit rather than only at initialization.

## Examples

Two synthetic scripts in the root directory:

- `simple_ntf.py` generates a tensor from random basis vectors, adds noise, and recovers the basis with `fit_transform`.
- `simple_ism.py` generates a matrix, builds a second view by permuting its columns and adding noise, and applies `fit_transform` to the pair to recover the shared structure.

And one on real data:

- `examples/PMC.ipynb` reproduces the published analysis of pre-existing medical conditions and cancer (doi 10.36922/aih.3427): two views of hazard ratios, one per sex, sharing the condition mode, with 100 bootstrap replicates behind the component-retention table. It needs the study's supplementary CSV, which is published but too large to ship; the notebook says where to put it. The same analysis through the R interface is `r-package/inst/examples/pmc_check.R`.

All of them use the names introduced in 2.1.0.

## Outlier resistance: Target Polish

[Target Polish](https://www.advestis.com/post/the-target-polish-a-new-approach-to-outlier-resistant-non-negative-matrix-and-tensor-factorization) modifies the *target* rather than the loss. A weight in [0, 1] is derived from the current residual by the CIM (correntropy) loss, and the data is pulled toward its mean where the residual is large; ordinary fast-HALS then runs against that polished target, so the fast kernel is used unchanged.

That fit is a **detector, not an estimate**, and its factors are discarded: on column-corrupted data its own NRMSE is 8.39, worse than not fitting at all, while its residual ranking is perfect. Its weights are thresholded into a binary mask -- with a floor so no row or column is left underdetermined -- and the data is refitted through that mask by the missing-value solver, from a fresh random start. Once the weights are binary the Khatri-Rao separation survives, so no weighted multiplicative refit is needed.

Since 2.2.0 it is reachable from `EnAInem`:

```python
fit = EnAInem(n_components=3, robust=True).fit_transform(X)
fit["factors"]          # the factors, fitted without the outliers
```

and the estimator exposes which entries it rejected:

```python
est = EnAInem(n_components=3, robust=True)
est.fit_transform(X)
est.outliers_           # boolean, True where an entry was rejected
est.used_               # True where an entry was used
```

Measured on a 120 x 25 problem at rank 3, as NRMSE on the entries that were *not* corrupted:

| | plain | robust | |
|---|---|---|---|
| 40 scattered outliers at 12 x max | 5.0664 | **0.0064** | 792x |
| 3 wholly corrupted columns | 0.8507 | **0.0063** | 135x |
| nothing corrupted | 0.0062 | 0.0073 | the cost of the flag, at this rank |

In both corruption cases the mask contains exactly the corrupted entries: every outlier flagged, no clean entry flagged. Missing values are supported, and are simply never candidates for the mask.

`init` has no effect under `robust=True`. The detector starts from a random point, because an SVD of data that may be corrupted is bent by the outliers it is looking for, and the refit that follows starts from an SVD of the data with those entries already masked out. Supplying `init='custom'` alongside `robust=True` warns, since the matrices passed are discarded.

Because the detector is random, **a robust fit is reproducible only if `random_state` is pinned**. It defaults to 0, so repeated calls agree; pass an int of your own to vary it deliberately. Left at None, the mask and the factors differ from run to run.

Sparse data needs one thing said about it. The scale the threshold is compared against is taken over the entries where the data is nonzero, because a model reproduces a sea of structural zeros almost exactly and including them collapses it. On a dense matrix the two sets coincide and this changes nothing. On the PMC study bundled here -- 4893 x 111, 91% zeros, no corruption present -- it is the difference between discarding 36% of the nonzero entries and discarding 4.9%, the latter being the same range as dense data. Inspecting `outliers_` before trusting a fit is still worth the minute it takes.

What does not fail is sensitivity. On PMC with outliers injected at known
positions, every configuration tried found 100% of them -- at 2x, 3x, 6x and
12x the data maximum, placed in zero and nonzero entries alike. It is
specificity that goes, and it goes worst when there is least to find: 200
planted errors are caught in full, and cost about 60 honest entries alongside
them.

The cost on clean data grows with rank, and is the thing to know before
switching the flag on speculatively. At rank 3 it is the 0.0073 above, some
20%. At rank 15 on clean data the robust fit reaches a median NRMSE of 0.1405
against 0.0085 for the ordinary fit on dense data, and 1.08 against 0.0063 on
sparse -- a factor of 16 and of 170. The cause is not the amount trimmed:
masking as many entries at random costs almost nothing. It is which entries.
The detector removes the hardest to fit, which at high rank are precisely the
ones the finer components exist to explain. If you do not know whether your
data has outliers, fit without the flag first and compare.

Two limits of detection. Specificity falls off below about 3x max for
scattered corruption on dense data, and structured corruption combined with
heavy missingness loses sensitivity from about 30% missing. Separately, a
*sparse* matrix whose corruption fills whole rows or columns can be missed
entirely at low rank -- 12 replicates in 20 catch nothing at true rank 3,
while rank 15 is clean -- because such corruption inflates the very scale the
threshold is measured against. Raising `target_polish_tau` towards 5e-2 fixes
that case; it is not the default because on PMC it discards 1,503 more real
entries for no detection gain.

`robust=True` is not available for ISM, which warns and fits without it, nor
for tensors, where it raises; neither path has been validated. Outliers can
still be removed from multi-view data by hand -- polish the concatenated
views, set the flagged entries to `NaN`, and fit ISM with
`force_all_finite=False` -- but that is a different analysis rather than a
robustness check on an existing one: the components that come out can change.

The figures come from `tests/test_polish.py`, which pins every seed and asserts them to three decimals, so they cannot drift without a test failing. `experiments/robust_polish/` holds the measurements behind the design, including the alternatives that were tried and rejected, and `METHODS.md` there derives why a binary weight keeps fast-HALS where a continuous one does not.

## R interface

An R package wrapping this one through [reticulate](https://rstudio.github.io/reticulate/) lives in [`r-package/`](r-package).

```r
remotes::install_github("paulfogel/enainem", subdir = "r-package")
library(enainem)
install_enainem()      # installs this Python package from PyPI, once
```

Coming from the Python side, the names line up as follows. The R interface
returns a named list rather than a dictionary, and uses R's spelling
conventions.

| Python | R |
|---|---|
| `res["metascores"]` | `fit$metascores` |
| `res["loadings"]` | `fit$loadings` (named by view) |
| `res["hhii"]` | `fit$hhii` |
| `res["relative_error"]` | `fit$relative_error` |
| `res["n_iter"]` | `fit$n_iter` |
| `res["violation"]` | `fit$violation` |
| `model.outliers_`, `model.used_` | `fit$outliers`, `fit$used` |
| `model.generate_tensor(res["factors"])` | `fitted(fit)` |

There is no `fit$B` in R: the R interface never had the unnamed form.

It provides `ntf()` and `ism()` and carries dimnames through to the results.
From R package 2.2.0 the two functions take the same arguments as `EnAInem`
and `fit_transform`, under the same names, `robust=True` included; the three
exceptions are listed in [`r-package/README.md`](r-package/README.md). Both
functions have full help pages, so `?ntf`, `?ism` and
`help(package = "enainem")` document every argument offline once the package
is installed.

The R package carries the version of the Python package it goes with: R x.y
works with Python x.y, and the third number is free on each side, so that
either can ship a fix alone. It is currently 2.2.0, for Python 2.2.x, and is
not yet on CRAN, which is why it installs from GitHub rather than with
`install.packages()`.


## Not yet implemented

The ILSM variant of the paper's Section 2.2.1(d) and the projection of new observations of Workflow 2; both are planned extensions.

## References and credits

If you use **enAInem**, please cite:

- **Fogel, P., Geissler, C., Augé, F., Boldina, G., & Luta, G.** (2024).
  Integrated sources model: A new space-learning model for heterogeneous multi-view data reduction, visualization, and clustering.
  *Artificial Intelligence in Health*. https://doi.org/10.36922/aih.3427

- **Cichocki, A., & Phan, A.** (2009).
  Fast Local Algorithms for Large Scale Nonnegative Matrix and Tensor Factorizations.
  *IEICE Trans. Fundam. Electron. Commun. Comput. Sci.*, 92-A, 708–721.
  https://doi.org/10.1587/transfun.E92.A.708

enAInem extends `BaseEstimator` from scikit-learn and uses its coordinate-descent kernels for the fast-HALS algorithm.

## License

MIT. See [LICENSE](LICENSE).

## Authors

- **Paul Fogel**
- **Christophe Geissler**
- **George Luta**
