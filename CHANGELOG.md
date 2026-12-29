# Changelog

What changes for someone using the package. The measurements and reasoning
behind each choice are in `experiments/robust_polish/DECISIONS.md` and
`METHODS.md`; the full history is in the git log.

## 2.5.0 (2026-12-27)

Changes to `robust=True` (Target Polish) and to `holdout`.

### Changed

- **The default threshold depends on the number of modes.**
  `target_polish_tau` now defaults to `None`: 0.1 for a matrix, 0.01 for an
  array of three modes or more. Before, it was 0.01 for both. A robust fit of
  a matrix therefore sets aside more entries than in 2.4.0; pass
  `target_polish_tau=0.01` for the earlier behavior. The threshold is the
  share of outliers the detector tolerates: outliers of equal size are
  detected only below a share of `1 / log(1 / tau)` of the entries, about 22%
  at 0.01 and 43% at 0.1. On images with 15% of their pixels whitened, 0.01
  sets aside about half of them and 0.1 nearly all
  (`experiments/robust_polish/17_orl_faces.py`).
- **A robust tensor fit is no longer checked by default.** In 2.3.0 and 2.4.0
  a tensor fitted with `robust=True` was always checked on held-out entries
  at a cut of 0.05 and could be refused. Nothing is held out now unless
  `holdout` is set, and nothing is refused unless `holdout_cut` is set. The
  rule is the same for matrices and tensors, and for robust and ordinary
  fits. For the earlier behavior:
  `EnAInem(robust=True, holdout=True, holdout_cut=0.05)`. The check remains
  recommended for robust fits of sparse arrays of three modes or more.
- **`init` now sets the start of the second stage of a robust fit.** The
  detection of outliers still starts at random. Before, `init` had no effect
  under `robust=True`. The default, `"nndsvd"`, is what was used before.

### Added

- **`holdout_cut`**, default `None`. With `holdout`, a fit whose relative
  error on the hidden entries exceeds the cut is tried on a second random
  draw, and `UnverifiedFitError` is raised if that fails too. It requires
  `holdout`. The cut depends on the data: fit once with `holdout=True` alone
  and set it somewhat above the `holdout_error_` obtained.
- **`init="nndsvda"`**: NNDSVD with its zeros filled with the mean of the
  data, the better start for dense data such as images. ISM treats it as
  `"nndsvd"`.
- A faster second stage for matrices with many entries set aside (more than
  about 15%): the masked entries are filled with the current fit between
  ordinary sweeps. Same solution; on a 1110 x 400 matrix at rank 40 a sweep
  takes about 25 times less. Not used for tensors, where it needs too many
  sweeps.
- In R: `ntf()` gains `holdout_cut` and `init = "nndsvda"`, and its
  `target_polish_tau` defaults to `NULL` with the same meaning as in Python.
  The R package requires the Python package at 2.5.0 or later.

### Repository only (not in the PyPI distribution)

- `paper/target-polish/`: LaTeX sources of the paper and its supplement.
- `experiments/robust_polish/`: scripts 32 (face images), 33 (start of the
  second stage) and 34 (time and error on data without outliers), and the
  ORL face images reduced to 37 x 30 pixels (`orl_37x30.npz`, credit AT&T
  Laboratories Cambridge).

## 2.4.0 (2026-12-25)

### Added

- **Held-out validation.** New `holdout`, default `False`. `True` hides 10%
  of the observed entries, drawn at random, fits the rest, and reports in
  `holdout_error_` the relative error on the hidden entries; the fit then
  continues on all entries from where it stands. A number in (0, 0.5] hides
  that share. It applies to matrices and tensors, with or without
  `robust=True`, and is reported, not acted on. The error on hidden entries
  is a criterion for choosing `n_components`. NTF only; ISM warns and ignores
  it. In R: `ntf(..., holdout = TRUE)` and `fit$holdout_error`.

### Changed

- **A robust tensor fit gets a second draw.** A tensor that fails its check
  on held-out entries is now checked again on a second random draw of hidden
  entries, and refused only if both fail. A fit accepted on its first draw is
  unchanged. On the 320 tensors of the measurement the refusals fall from 61
  to 48 with no further poor fit accepted
  (`experiments/robust_polish/13_holdout_draws.py`).
- Package metadata: Christophe Geissler is credited as a contributor to
  earlier versions (R role `ctb`; named in the README), no longer as an author.

### Corrected

- The 2.3.0 entry says that without line-wise corruption the threshold does
  not move. That holds on the design the rule was set on. On two tensor
  designs tried since, it rose by one or two steps in 4 of 80 fits without
  outliers, with a few hundred more entries set aside
  (`experiments/robust_polish/15_rule_on_later_designs.py`).

## 2.3.0 (2026-12-25)

Changes to `robust=True` only. It now accepts tensors.

### Changed

- **The outlier threshold adapts.** New `adaptive_tau`, default `True`. A
  fixed threshold misses corruption that fills whole rows or columns of a
  sparse matrix, and nothing in the output says so. The threshold is now
  raised above `target_polish_tau`, up to 0.5, while the rejected entries
  concentrate onto whole lines beyond what chance explains; a line that is
  at least 90% rejected is then rejected whole. Lines with fewer than 10
  observed entries are not counted. `tau_` holds the threshold used. On data
  without line-wise corruption the threshold does not move.
  `adaptive_tau=False` keeps the fixed threshold.
- **A fit that runs away is refused.** When no refit stays within 10 times
  the largest observed value, after up to 8 further starts, `fit_transform`
  raises `DivergedFitError` instead of returning factors. `outliers_`,
  `used_` and `tau_` are still set. Before, such a fit was returned silently.
- The masked solver no longer updates a loading that no kept entry
  determines. Results are unchanged wherever every loading is determined.

- **Tensors are accepted, behind a check.** A tensor is fitted on 90% of its
  entries, drawn at random, and the fit is judged on the other 10%. Above a
  relative error of 0.05 on those, `fit_transform` raises
  `UnverifiedFitError`; otherwise the fit is extended to all entries from a
  warm start. `holdout_error_` holds the error. The check refuses mostly on
  sparse tensors, some sound fits included. Matrices are fitted as before.

### Added

- `enainem.DivergedFitError`, `enainem.UnverifiedFitError`.
- `tau_` and `holdout_error_` on the estimator after a robust fit.
- `experiments/robust_polish/`: numbered scripts for the measurements in
  `DECISIONS.md`.

### Changed (R package, 2.3.0)

- `ntf()` gains `adaptive_tau`, returns `tau` and `holdout_error` under
  `robust = TRUE`, and accepts tensors there.
  Requires the Python package at 2.3.0 or later.

## 2.2.2 (2026-12-24)

Documentation only; the code is the same as 2.2.1.

- README: the Target Polish section is shortened to what the option is for
  and how to call it; the detail stays in `DECISIONS.md` and `METHODS.md`.
- The analysis in `examples/PMC.ipynb` is described as work in progress, not
  as published.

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
- `shuffle` (default `False`): visit the components in a random order inside
  the solver, redrawn at every sweep, as scikit-learn's NMF does. The fit then
  depends on `random_state` whatever `init` is, which lets a solution be
  checked against the order of its components.

### Fixed

- Regularization of NTF (`alpha`, `l1_ratio` in `fit_transform`) works. It
  could not be used: `alpha` was documented as one value per mode and checked
  as a single number. Three corrections: the argument is accepted as
  documented; the penalty on a mode is scaled by the sizes of the other modes,
  as scikit-learn does for matrices; and `l1_ratio=0` now gives an L2 penalty,
  where it gave none.
- A penalty on some modes only now holds. It used to fade as iterations grew,
  the unpenalized modes absorbing the scale of the penalized ones. The columns
  of unpenalized modes are held at a fixed length, and such a fit stops on the
  change of its factors.

### Changed

- The warning "Maximum number of iterations reached" is off by default.
  Pass `warn_convergence=True` to have it back, or compare `n_iter_` with
  `max_iter`. One ISM fit runs many inner fits that stop there by design, so
  the warning was mostly noise. No other warning is affected.
- `tol` defaults to 1e-6, no longer 1e-4. The examples and the R interface
  already passed 1e-6 explicitly; a call that relied on
  the default now iterates longer and can differ in the last decimals.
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
- `fit_polished_coordinate_descent`, which 2.0.x documented for direct import
  from `enainem._polish`, is now `_fit_polished_coordinate_descent`, private
  like the other solvers. Use `robust=True`.

### Changed (R package, 2.2.0)

- The R package takes the version of the Python package it goes with: R x.y
  works with Python x.y, and the third number is free on each side. It was
  0.1.3. A Python module older than the R package needs is reported at the
  first call, with the command to update it.
- `ntf()` and `ism()` take the same arguments as the Python estimator.
  `ntf()` gains `robust`, `target_polish_tau`, `n_restarts`, `B`, `update`,
  `alpha`, `l1_ratio`,
  `use_randomized_svd` and `dim_order` (counted from 1), and returns
  `violation` and, for a robust fit, `outliers` and `used`. `ism()` gains
  `max_iter_int`, `n_iter_mult`, `use_fast_mult_rules`, `update_embed` and
  `use_randomized_svd`, and returns `H_embed`, `Q_embed` and `X_embed`. Both
  take `warn_convergence` and `shuffle`.
- `fitted()` on an `ntf()` result rebuilds the array, as `generate_tensor`
  does.
- Requires the Python package at 2.2.1 or later.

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
