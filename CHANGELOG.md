# Changelog

What changes for someone using the package. The measurements and reasoning
behind each choice are in `experiments/robust_polish/DECISIONS.md` and
`METHODS.md`; the full history is in the git log.

## 2.2.1 (2026-12-24)

Includes 2.2.0, which was never published on PyPI.

### Added

- `EnAInem(n_components=k, robust=True)`: an outlier-resistant fit (Target
  Polish) for matrices. Outlying entries are detected, masked, and the model
  is refitted on the entries that remain. New, and validated on generated data
  and on one real study.
- `outliers_` and `used_` on the fitted estimator: boolean arrays marking the
  entries the robust fit rejected and kept.
- `robust=True` accepts missing values (`force_all_finite=False`).
- `target_polish_tau` (default 1e-2): the detection threshold. Raise it
  towards 5e-2 for a sparse matrix with heavily corrupted rows or columns.
- `n_restarts` (default 1): number of restarts of the robust refit, the best
  being kept. 5 restarts cost roughly 2.4x the call.

### Changed

- Under `robust=True`, `relative_error` is computed over the entries the fit
  used, not over every observed entry.
- Under `robust=True`, `init` has no effect. `init='custom'` warns and the
  supplied matrices are discarded.
- A robust fit is reproducible only with `random_state` fixed. It defaults to
  0, so repeated calls agree unless it is set to `None`.
- `robust=True` on ISM warns and fits without outlier resistance. On tensors
  it raises.
- Internal: `core.py` is split into 7 modules and private helpers are renamed.
  No change to the public API or to any result without `robust=True`.

### Known limits

- `robust=True` on data with no outliers still removes entries and costs
  accuracy: about 20% at rank 3, far more at high rank. It is not a free
  default; inspect `outliers_` before trusting a fit.
- Sparse data whose corruption fills whole rows or columns can be missed
  entirely at low rank. Raising `target_polish_tau` fixes that case.
- Detection weakens for scattered outliers below about 3x the largest clean
  value, and for structured corruption with more than about 30% missing.
- The evidence is matrices only; no tensor has been tested.

## 2.1.0 (2026-12-23)

### Added

- Named result keys. ISM: `res["metascores"]`, `res["loadings"]`,
  `res["factors"]`. NTF: `res["factors"]`. Both: `res["hhii"]`. They are
  aliases, not copies; `res["B"]` and `res["HHIi"]` are unchanged and still
  work.
- Fitted attributes, as in scikit-learn: `metascores_`, `loadings_`,
  `factors_`, `hhii_`, `relative_error_`, `n_iter_`.
- Both READMEs carry a table mapping the Python names to the R names.

### Changed

- Internal: ISM holds one `View` object per view, in preparation for views
  that are tensors. Results are bit-identical.

### Fixed

- `fit_transform`'s documentation now describes the keys it returns, and the
  class documents its fitted attributes.

## 2.0.1 (2026-12-22)

No change to any result on the default path.

### Fixed

- `init="random"` now has an effect on ISM. It was accepted and silently
  replaced by `"nndsvd"`, so a multi-start over `random_state` returned the
  same fit every time.
- Corrected the Target Polish figures quoted in the README.

### Changed (R package)

- `ism()` exposes `init`, as `ntf()` does.
- Breaking: `ntf()` returns its mode factor matrices as `factors`, no longer
  `loadings`. `ism()` gains the same `factors` list; `loadings` now always
  means the per-view mappings of `ism()`.

## 2.0.0

First release from the new repository. The constructor signature breaks;
results on complete data are unchanged from 1.x.

### Breaking

- Removed `n_completions`, `integrator`, `irc_parallel_fit_1` and
  `irc_parallel_fit_2`, with the random completions they configured. The code
  is kept in `attic/removed_in_2_0.py`, outside the package.
- Removed `target_polish`, `target_polish_fraction` and
  `target_polish_threshold`. Target Polish returns as `robust=True` in 2.2.1.

### Added

- Missing values are fitted, not imputed: with `force_all_finite=False`,
  `NaN` entries are excluded from the loss.
- ISM raises when a row has no observed value in some view, naming the view
  and the rows. NTF warns in the analogous case.

### Fixed

- Metascores `B` supplied with `init="custom"` are now used.
- A Fortran-ordered `B` (as passed from R through `reticulate`) no longer
  degrades the fit.
- `H_mask` works, and its zeros hold for the whole fit.
- `NaN` input is accepted on scikit-learn 1.6 and later.

### Changed

- Packaging moved to `pyproject.toml`, with version ranges in place of exact
  pins. `pandas` and `dask` are no longer dependencies.
- Parallel operations, and the Jupyter guard that disabled them, are removed.

### Known limits

- The ILSM variant and the projection of new observations (Workflow 2 of the
  paper) are not implemented.
