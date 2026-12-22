# Changelog

## 2.0.0

First release from the new repository. The version jump records a deliberate
break in the constructor signature; the numerical behavior on complete data is
unchanged, and results published with 1.x still reproduce.

### Breaking

- Removed the constructor parameters `n_completions`, `integrator`,
  `irc_parallel_fit_1` and `irc_parallel_fit_2`, along with the random
  completions path they configured. Passing any of them is now an error.
- Removed the constructor parameters `target_polish`,
  `target_polish_fraction` and `target_polish_threshold`. Target Polish itself
  is **not** gone: see below.
- The completions code is preserved for reference in
  `attic/removed_in_2_0.py`, outside the package.

### Added

- **Missing values are fitted rather than imputed.** With
  `force_all_finite=False`, entries marked `NaN` are excluded from the loss:
  the solver minimizes `|| M * (X - [[B]]) ||^2` over the observed entries.
  Implemented in `enainem/_weighted.py` as a weighted fast-HALS, in two
  equivalent formulations dispatched on the missing fraction — a correction
  summed over missing entries when few are missing, an explicit masked
  residual when many are. Complete data keeps the unweighted path untouched.

  On a 300 x 40 problem at rank 4, held-out NRMSE is 0.009 at 5%, 20% and 40%
  missing, matching the complete-data fit. The random completions it replaces
  measured 0.556 to 0.610 across every integrator and completion count, against
  0.562 for a single fit on mean-filled data.

- **Target Polish is now a solver of its own**, in `enainem/_polish.py`. In
  1.x it was interleaved with the ordinary solver and neither was easy to
  read; the two are now separate, at the cost of one duplicated HALS loop, and
  the ordinary path contains no polish code. It is not reachable from
  `EnAInem` pending validation, and is called directly as
  `fit_polished_coordinate_descent`. It is exercised on every CI run so that
  it cannot decay unnoticed, which is what happened to it under 1.x.

  Measured for the first time, as NRMSE on uncorrupted entries of a 120 x 25
  problem at rank 3. With 40 scattered outliers: CIM 0.0086, Huber 0.5232, L1
  5.3534, L21 5.6766, against 5.3541 unpolished. With 3 wholly corrupted
  columns: CIM 0.2586, L21 0.2841, Huber 0.6710, L1 0.8507, against 0.8507
  unpolished. CIM resists both; L21 resists column corruption, which is what a
  column-wise loss is for. L1 tracks the unpolished solver to four figures in
  both cases and is recorded as an expected failure.

- **ISM refuses a wholly missing view.** A row with no observed value in some
  view now raises, naming the view and the rows. Previously such a row was
  driven to zero by the embedding, the tensor read the zeros as measured, and
  the view's slice collapsed — a fit worse than mean-filling, reported with a
  plausible-looking error. NTF warns instead of raising in the analogous case,
  where only that factor row is undetermined and the rest of the fit stands.

- Tests for missing values (`tests/test_weighted.py`), for Target Polish
  (`tests/test_polish.py`) and for ISM initialization
  (`tests/test_ism_init.py`).

### Fixed

- **Supplied metascores `B` are now used.** `concat.H` was left at its all-ones
  default when `B` was supplied with `init="custom"`, so the straightening loop
  started from a view-mapping unrelated to the data and did not recover. An
  exact optimum passed in as `B` came back with a far larger relative error
  than it went in with; on synthetic data, 0.4684 against a reference of
  0.1337, now 0.1327.

- **A Fortran-ordered `B` no longer wrecks the fit.** It was accepted without
  complaint and then fitted badly (0.84 against 0.10 for identical values).
  `B` is coerced to C order on entry. This is easy to hit from callers that
  hand over column-major arrays, R through `reticulate` among them.

- **`H_mask` works.** It had four compounding defects: the shape check tested
  the wrong axis; `H_mask` carried no type annotation in the `Concat`
  dataclass, so it was a class attribute rather than a field; the array was
  never allocated before being filled; and the mask was not re-applied after
  the components were mixed by the straightening rotation, so its zeros
  survived or not by luck. H* was measured about 0.64 away from the identity
  throughout straightening, so the mixing is real.

- **`_check_init` no longer raises on the ISM path**, where `X` is a list of
  views and `X.shape[0]` is not defined.

- **Missing values reach the solver at all.** `check_array` was still being
  passed `force_all_finite` at two call sites; scikit-learn renamed it to
  `ensure_all_finite` in 1.6 and removed it in 1.8, so any `NaN` input was
  rejected at validation on a current scikit-learn.

- `_initialize_ntf` fills missing entries with the observed mean before the
  SVD-based initializations, which cannot see `NaN`. Only the starting point is
  filled; the objective is not.

### Changed

- Packaging moved from `setup.py` to `pyproject.toml`. Exact pins relaxed to
  ranges, and `pandas` and `dask` dropped — both were declared but unused.
- Removed the Jupyter guard that disabled parallel operations, together with
  the parallelism it disabled.
- Dropped `enainem/enainem.py`, a stale duplicate of `core.py` that was not
  exported.
- Collapsed a `try`/`except` in `_check_params_ism` whose two branches had
  become identical, and removed stale comments in `simple_ntf.py` describing
  `nan_handler`, `solver` and `RANDOM_FOREST` options that do not exist.
- Removed unused imports.

### Known limitations

- The L1 robust loss has no measurable effect, tracking the unpolished solver
  to four figures. In `robust_weights` the L1 weights are `1 / (|E| + eps**2)`
  with `eps = X.var() / n_components`, so where `eps**2` dominates the
  residual the weights are near-constant. Whether the scaling is wrong or the
  test is unrepresentative is not established; recorded as an expected
  failure.
- The ILSM variant and the projection of new observations (Workflow 2 of the
  paper) are not implemented.
