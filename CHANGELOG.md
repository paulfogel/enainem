# Changelog

## 2.2.1 (2026-12-24)

Measured against the PMC study the day after 2.2.0, which changed what the
feature can honestly claim.

### Fixed

- `robust=True` no longer raises on ISM. It reached the matrices-only guard,
  because ISM embeds the views in a tensor, and the message told a user who had
  passed two matrices that their input was not a matrix. Outlier resistance is
  now switched off for ISM's internal fits, with a warning saying so, rather
  than failing.

  The natural fix -- polishing ISM's preliminary NMF, the one fit there that
  sees the views as a matrix, whose mask is not carried forward and would
  therefore act as an outlier-resistant initialization rather than as data
  exclusion -- was tried three times and is not worth having. With the scale
  over every entry it destroyed the model (relative error 138 to 653 across
  seeds). With the scale over nonzero entries it improved to 0.79, 7.6 and
  61.5, still unstable. With the refit started from `nndsvd` of the masked
  data it became exactly reproducible, 0.794656 on every seed -- the
  instability had been the random start all along.

  What is left is that it gains nothing. Scored on the entries the detector
  keeps, the polished and unpolished fits are a tie, 0.806144 against
  0.806482; the headline figure moves only because a robust fit is then scored
  on 2406 entries it was told to ignore. PMC has no contamination for the
  feature to find, so the flag changes the published number and nothing else.
  Switched off for ISM, with a warning, and the reasoning recorded in
  `_fit_integrate_sources`.

### Fixed (2)

- The floor that keeps a line identifiable could restore outliers it had
  correctly identified. Its guard, `_MIN_RESTORE_WEIGHT`, was calibrated
  against scattered outliers whose weights land near 1e-31; corruption filling
  a whole line is partly accommodated by the model, so its weights land just
  under `tau` -- 9.65e-03 against 1e-2 -- above the guard, which let them back
  in at `2 * rank` per corrupted column. The cutoff is now
  `max(_MIN_RESTORE_WEIGHT, tau)`, so an entry the threshold condemned is
  never restored.

  This raises median sensitivity on sparse column corruption from 75-95% to
  100%, leaves the twelve cells not involving it unchanged to four decimals,
  and adds no false positive anywhere.

  It does not make that case usable. Read as the worst of ten replicates
  rather than the median, sparse data with structured outliers still catches
  0% in four replicates of ten whenever the true rank is low, at any
  magnitude. The outliers are plainly visible -- their residuals run 1e6 to
  1e9 times the clean ones -- but they inflate the mean squared residual that
  serves as the CIM scale, so their weights land at 1.2e-02 to 1.9e-02 against
  a `tau` of 1e-2 and fall on the wrong side of it. A median-based scale fails
  the other way, condemning honest data wholesale. **Sparse data with
  structured outliers is outside what this feature handles**; scattered
  outliers on sparse data, and both kinds on dense data, are validated.
  Section 9 of `experiments/robust_polish/METHODS.md` has the measurements.

### Changed

- The masked refit starts from `nndsvd` of the data with the flagged entries
  zeroed, not from a random start. The usual objection to `nndsvd` here --
  that it takes an SVD of a corrupted matrix, so the start is bent by the
  outliers -- does not apply once they are masked out. Accuracy is unchanged
  on every case measured, to three decimals on the synthetic figures and entry
  for entry on the PMC masks; what changes is that the robust path is now
  reproducible.
- The CIM scale is taken over the entries where the data is nonzero, not over
  every entry. On a dense matrix the two are the same set and nothing changes;
  on a sparse one it is the difference between the feature working and not. A
  model reproduces a sea of structural zeros almost exactly, so including them
  collapses `mean(E^2)`, and a threshold calibrated against that then condemns
  the real values.

  Measured on the PMC study -- 4893 x 111, 91% zeros, no corruption present --
  the flag discarded **36.3% of the nonzero entries** before this change and
  **4.9%** after, which is the same range as the 2.7% on dense clean data. With
  200 outliers planted at 3x the maximum: 2,462 false positives before, 54
  after, detection unchanged at 100% in both. On synthetic data at 70% and 91%
  zeros, over-trimming falls by 3x and 8x. Dense results are unchanged entry
  for entry.

  Found by inspection rather than by the tests, which had no sparse case at
  all; the dense synthetic grid behind 2.2.0 gave no warning of any of this.

### Documentation

- The 2.2.0 figures were measured on dense synthetic matrices. The sparse
  behavior above is now recorded in the README and in
  `experiments/robust_polish/METHODS.md`, together with what does *not* fail:
  on PMC with outliers injected at known positions, 100% were found in every
  configuration tried -- at 2x, 3x, 6x and 12x the data maximum, placed in
  zero and in nonzero entries alike. Sensitivity was never the problem.

- Specificity is still worst when there is least to find: with the corrected
  scale, 200 planted errors cost 54 honest entries, where 7,061 cost none. The
  scale's generosity is proportional to the contamination, so a light
  contamination is the awkward case. `tau` remains a constant compared against
  a fitted scale, which is the open problem.

## 2.2.0 (2026-12-24)

### Added

- Target Polish is reachable from the estimator: `EnAInem(n_components=k,
  robust=True)`. It was present but unreachable in 2.0.x and 2.1.0, callable
  only by importing a private module, and the README said so. The feature is
  new, and validated by the author on generated data with the help of an AI.

- The estimator exposes which entries the robust fit rejected, as
  `outliers_` (True where rejected) and `used_` (True where kept). The mask
  was previously computed and discarded, which left the one thing a user most
  wants to see unavailable.

- Missing values are supported alongside outlier resistance, where they were
  refused before. The documented reason for refusing them -- polishing pulls
  the target toward a mean that has no meaning for an unmeasured entry -- is
  true of the target, and is a reason to leave those entries alone rather than
  to refuse the data. The polished target now keeps NaN where the data does,
  and the solver inside it is the missing-value fast-HALS.

- `experiments/robust_polish/`, holding the measurements behind the redesign
  and `METHODS.md`, which derives why a binary weight keeps fast-HALS where a
  continuous one does not, so it can be read without the AIH appendices.

### Changed

- The second stage is gone. Target Polish refitted against the true data under
  weighted multiplicative rules with the final weights held fixed; it now
  thresholds the weights into a binary mask and refits through that mask with
  the missing-value solver, from a cold start. Once the weights are binary the
  Khatri-Rao separation survives, so the sub-linear multiplicative solver the
  framework exists to avoid is no longer needed anywhere. On a 120 x 25 problem
  at rank 3, NRMSE on the uncorrupted entries: 40 scattered outliers 0.0273 ->
  0.0064, three corrupted columns 0.2586 -> 0.0063, against 5.0664 and 0.8507
  for an ordinary fit. The mask contains exactly the corrupted entries in both.

  The refit starts cold deliberately. Reusing the detector's factors -- which
  is what the old second stage did -- costs a factor of 30 on the first round:
  the polished fit's residual *ranking* is excellent while its factors are not,
  scoring NRMSE 8.39 on column-corrupted data, worse than not fitting at all.

- CIM is the only loss. Huber's weights decay as `c/|E|` and never approach
  zero, so there is no gap in which to put a threshold; the column-wise L21
  diverges against an elementwise mask, since a column-wise weight and an
  elementwise mask are the wrong shapes for each other. Both are reproduced
  under `experiments/robust_polish`, with the retired second stage, on the
  precedent of L1 at 2.0.0.

- `relative_error` from the robust solver is scored over the entries the fit
  used, not every observed entry. The outliers are observed, and the method
  identifies them and then refuses to reproduce them by design, so scoring
  against them returned about 0.99 however well the fit had gone -- and
  returned a *better* number when detection failed and the model fitted some
  outliers.

### Fixed

- `tests/test_polish.py` asserts the measured figures to three decimals.
  Its previous assertions were loose enough to pass under two different
  measured sets, which is how the pre-2.0.1 figures drifted unnoticed while
  the README claimed the solver could not decay unnoticed.

### Known limits

- `robust=True` raises on tensors. The code path handles any number of modes
  but no tensor has been tested, and the evidence is synthetic matrices only.
- Specificity falls off below about 3 x max for scattered corruption, and
  structured corruption with more than about 30% missing loses sensitivity.
- The flag costs about 20% in accuracy when there are no outliers, so it is
  not a free default.

## 2.1.0 (2026-12-23)

### Added

- The factors a fit returns now carry names saying what they are. For ISM,
  `res["metascores"]` and `res["loadings"]`; for NTF, `res["factors"]`; and
  `res["hhii"]` beside the existing `HHIi`. `res["B"]` held both -- a list of
  factors for NTF, a nested `[metascores, loadings]` for ISM -- under one key
  named for the solver's variable rather than for the meaning. It is unchanged
  and still works; the new names are aliases to the same objects, not copies.

- ISM results also carry `res["factors"]`, the shared-mode factors as a list,
  which is the name and the shape NTF already uses. There is one shared mode
  today, so the list has length 1 and `res["metascores"]` is an alias for its
  single element. It is a list now rather than when it first has to hold two:
  should ISM later integrate tensors sharing N-1 modes, the list grows and no
  new name has to be introduced.

- Results are also left on the estimator with a trailing underscore, as
  scikit-learn does: `model.metascores_`, `model.loadings_`, `model.factors_`,
  `model.hhii_`, `model.relative_error_`, `model.n_iter_`. The package
  described itself as following scikit-learn conventions while returning
  everything in a dictionary and setting no fitted attributes at all.

  Both READMEs now carry a table mapping the Python names to the R ones, which
  is what anyone porting a script between the two needs and had to work out
  for themselves.

  Nothing is deprecated or removed.

### Changed

- The ISM internals carry a `View` object per view in place of the
  `(start, stop)` index tuples they passed around. Those tuples describe a
  block of columns in a two-dimensional concatenation; a view that is itself
  a tensor cannot be described that way, which is what stood between the
  present code and integrating tensors that share all but one mode.

  No arithmetic changed. Verified bit-identical: the PMC reference fit to the
  last bit (4 of 4 arrays, largest difference exactly 0) and 38 arrays across
  8 configurations covering 2 and 3 views, n_embed above n_components, 15%
  missing, a non-default sparsity coefficient, update_embed off, the slow
  multiplicative rules and an H_mask.

  Two pieces of aliasing that the old code left implicit are now stated,
  because both are load-bearing and a clean reimplementation would get them
  wrong. A view's mappings are sliced from `concat.H` on demand rather than
  held, since `concat.H` is rebound -- not mutated -- at four points, so a
  slice taken at setup would go stale after the first round with the right
  shape and no error. And the integration updates `concat.H` in place through
  that slice: there is no assignment back, so copying it would stop the
  updates propagating, silently.

  `Concat` now holds only what is genuinely global: `X`, which the
  preliminary NMF fits whole and the relative error is measured against, and
  `H` with its mask, the shared mapping whose sparsification sorts each
  column across every view at once. The data with missing entries zeroed and
  the observation weights moved to `View`, being per-view quantities that
  nothing read whole. This saves no memory -- the per-view copies sum to the
  same total -- but they are now derived from each view's own data instead of
  sliced out of a two-dimensional concatenation, which a tensor view cannot
  be.

  The two per-view arrays use the notation of `enainem._weighted`, which
  carries the derivation: `M` for the 0/1 indicator of observed entries and
  `X0` for the data with missing entries set to zero. They were `X_weight`
  and `X_nan_to_0`, which hid that the integration's multiplicative updates
  and the weighted fast-HALS solver restrict the fit to the observed entries
  in the same sense. "Weight" was the more misleading of the two: the mask is
  binary, and that it is binary is exactly what the derivation turns on.

  The rescaling inside the integration uses the norm of the shared `B` rather
  than of the per-view `B_view`, which differ by that point. That is
  deliberate -- every view is put on the scale of the shared metascores -- and
  is now said so in the code.

### Fixed

- Documentation audited against the code. `fit_transform` documented only the
  original keys, so the README and `help()` disagreed; its Returns section now
  leads with the named keys and records the older spellings beneath them. The
  class gains an Attributes section for the fitted attributes.

- `_fit_integrate_sources` described its returned `B` as the nested
  `[metascores, loadings]` that `fit_transform` exposes. It returns the
  metascores alone; the caller assembles the pair.

- `_weighted.fit_weighted_coordinate_descent` described its signature as that
  of `_fit_coordinate_descent` "minus the target-polish arguments". Those
  arguments left `_fit_coordinate_descent` at 2.0.0, so the two now match
  exactly.

- The reference in `_fit_integrate_sources` read "Integrated sources model: B
  new space-learning model", an `A` lost to some earlier find-and-replace.

- `_svd` and `_nndsvd` accepted a `random_state` they never used: both SVD
  routines are seeded with `_SVD_SEED`. The parameter is removed, so the
  signatures no longer promise an effect the code does not have. Both are
  private; nothing public changes.

## 2.0.1 (2026-12-22)

A patch release: one silent no-op fixed, and two documented figures corrected.
No change to any computed result on the default path.

### Fixed

- `init="random"` now has an effect on ISM. It was accepted and then silently
  discarded: `_fit_integrate_sources` overwrote `init` with `"nndsvd"` one
  line before the only call that would have read it, so a multi-start over
  `random_state` returned the same fit every time with no warning. The
  override is now lifted for the preliminary NMF on the concatenated views,
  and only for that call -- the integration NTF and the straightening loop
  still start from the data-driven initialization, so variation across seeds
  has a single identifiable source.

  The default is unchanged, and the default path is bit-identical: when
  `init != "random"` the new branch does nothing. Results published from the
  default path, the PMC analysis included, are unaffected.

  Measured on a synthetic rank-5 problem with three views, a random start beat
  the default in 6 of 8 seeds (best 0.235 against 0.253, worst 0.419), with
  mean HHII falling from 9.8 to 9.2 -- so the better fits are not bought with
  denser loadings.

- Corrected the scattered-corruption figures recorded for Target Polish in
  `README.md` and the docstring of `tests/test_polish.py`. The numbers given
  there (CIM 0.0086, Huber 0.5232, L21 5.6766, unpolished 5.3541) were not
  produced by the setup in that file and could not be reproduced from it; the
  unpolished baseline differed too, so the discrepancy was in the setup rather
  than in any loss. Measured from the test's own pinned seeds, the figures are
  CIM 0.0273, Huber 0.1938, L21 6.1656, unpolished 5.0664. The column figures
  were correct and are unchanged.

  The conclusions are unaffected: CIM resists both kinds of corruption, L21
  column corruption only, Huber scattered corruption only. Huber comes out
  better on scattered outliers than the old figure suggested. Nothing in the
  solver changed -- only what was written about it.

### Changed

- The R `ism()` wrapper exposes `init`, matching `ntf()`.

- The R `ntf()` returns its mode factor matrices as `factors` rather than
  `loadings`, and `ism()` gains the same `factors` list. `loadings` meant two
  different things across the two functions, and the lists were not even
  aligned: `ntf()$loadings[[1]]` is the analogue of `ism()$metascores`, not of
  `ism()$loadings`. `loadings` now means one thing throughout -- the per-view
  mappings of `ism()`.

  The PARAFAC literature does call the mode factor matrices loadings, so the
  old name was not wrong in isolation, only beside `ism()`. Breaking, but at
  the cheapest possible moment: version 0.1.3, not on CRAN, no known
  dependents.
- The R package is documented in the main README: help pages, separate
  versioning, and why it installs from GitHub rather than CRAN.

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
  problem at rank 3. With 40 scattered outliers: CIM 0.0086, Huber 0.5232,
  L21 5.6766, against 5.3541 unpolished. With 3 wholly corrupted columns:
  CIM 0.2586, L21 0.2841, Huber 0.6710, against 0.8507 unpolished. CIM resists
  both; L21 resists column corruption, which is what a column-wise loss is for.

- A fourth robust loss, **L1, was removed** for having no measurable effect: it
  tracked the unpolished solver to four significant figures on both problems
  (5.3534 against 5.3541, and 0.8507 against 0.8507). The suspected cause is
  the scale of `eps` in its weights, unconfirmed; the branch and the diagnosis
  are preserved in `attic/removed_in_2_0.py`. `ROBUST_LOSSES` is now
  `("CIM", "Huber", "L21")` and `robust_weights` refuses anything else.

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

- The ILSM variant and the projection of new observations (Workflow 2 of the
  paper) are not implemented.
