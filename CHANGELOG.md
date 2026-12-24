# Changelog

## 2.2.1 (2026-12-24)

Measured against the PMC study the day after 2.2.0. Rationale and figures for
all of this: `experiments/robust_polish/DECISIONS.md`.

### Fixed

- The CIM scale is taken over entries where the data is nonzero, not over
  every entry. Dense data is unchanged; on sparse data it is the difference
  between working and not. PMC, no corruption present: 36.3% of nonzero
  entries discarded against 4.85%.
- Stage 1 starts from a random point instead of the estimator's `init`, which
  defaulted to an SVD of the *corrupted* matrix. That start missed outliers in
  6 replicates of 40 on sparse data and 5 of 40 on dense; a random start
  missed none. The refit keeps `nndsvd`, where the entries are already masked
  out: detector random, refit nndsvd.
- The refit uses its own tolerance, `_REFIT_TOL = 1e-4`, not the caller's.
  From 1e-6 that costs nothing and saves a third of the iterations; 1e-3 and
  looser break the restart comparison before degrading any single fit, since
  under-converged candidates get ranked on noise. Other callers of the
  weighted solver, ISM and NTF with missing values included, are untouched.
- The refit starts from `nndsvd` of the masked data rather than at random.
  Same accuracy everywhere measured; the robust path is now reproducible.
- Flagged entries enter the initializer as NaN, not zeros, so they are
  mean-filled rather than asserted to be zero. Start and solver now agree on
  what is missing.
- The identifiability floor could restore outliers it had correctly found,
  because its guard was calibrated against weights near 1e-31 while
  line-filling corruption lands just under `tau`. Removed; see below.
- Loadings of a line the mask empties are zeroed. They previously kept an
  initializer artifact that read like an estimate. Cannot affect any other
  entry.
- `robust=True` no longer raises on ISM. It warns and fits without outlier
  resistance. Polishing ISM's preliminary NMF was tried and does not pay: it
  ties the unpolished fit on the entries the detector keeps, 0.806144 against
  0.806482.

### Added

- `robust=True` no longer computes an `nndsvd` start it then discards. The
  detector overrides it for every updatable mode, so the SVD was pure waste:
  on PMC at rank 10 the call drops from 1.516s to 1.035s, 32%.
- Documented that a robust fit is reproducible only with `random_state`
  pinned, the detector being random whatever `init` says. It defaults to 0, so
  repeated calls already agree.
- A warning when `init='custom'` is combined with `robust=True`: `init` has
  no effect under the flag -- the detector starts random and the refit from an
  SVD of the masked data -- so supplied matrices are discarded. Documented on
  both parameters and in the README. `nndsvd` and `random` are silent.
- `target_polish_tau` on `EnAInem`, default 1e-2 as before. Raise it towards
  5e-2 for a heavily line-contaminated sparse matrix. Not the default because
  on PMC 5e-2 discards 1,503 more real entries for no detection gain.
- `n_restarts` on `EnAInem`, default 1, so nothing changes unless asked. The
  refit is non-convex and can land in a poor local optimum with detection
  perfect: over 40 replicates the worst came out 14x the median, and 40x the
  iterations does not escape it. Five restarts take that worst case from
  0.0795 to 0.0057, at roughly 2.4x the call on a problem the size of PMC.
  Every restart shares one mask, so selecting on the objective over the kept
  entries is a valid comparison; across different masks it would not be.

- `experiments/robust_polish/DECISIONS.md`: every non-obvious choice in
  `_polish.py` with the measurement behind it.

### Changed (internal)

- `core.py` is split into one module per concern and now holds `EnAInem`
  alone, 1,962 lines to 821:

      _common.py   primitives; imports nothing from the package
      _init.py     _svd, _nndsvd, _initialize_ntf, _SVD_SEED
      _weighted.py the missing-value solver
      _hals.py     fast-HALS, the ordinary solver
      _ism.py      View/Concat/Embed and the ISM fit
      _polish.py   the robust path
      core.py      the estimator

  `_ism` depends only on `_common`: `_fit_integrate_sources` receives the
  estimator as an argument and calls back into it, so nothing there imports
  `core`.

- Two leaf modules, `_common.py` and `_init.py`, carved out of `core.py`
  (the first step of that split). `_common` holds the primitives every solver needs --
  `EPSILON`, `norm`, `_ensure_minimum`, `_generate_tensor`, `_nan_to_0`,
  `_my_update_coordinate_descent` and the warning classes -- and imports
  nothing from the package. `_init` holds `_svd`, `_nndsvd`, `_initialize_ntf`
  and `_SVD_SEED`.

  This fixes a real defect rather than rearranging: `core` imports `_polish`
  and `_weighted`, which needed `core`'s primitives in return, so they
  imported them from inside their own functions to dodge the cycle -- four
  places. The dependency graph is now acyclic and every import is at module
  level.

### Changed (internal)

- The ISM helpers are prefixed `_ism_` rather than `_is_`: `_ism_setup`,
  `_ism_integrate_views`, `_ism_make_H_sparse`, `_ism_view_indexes`. `_is_`
  collided with the convention that `is_*` names a boolean predicate, so
  `_is_setup` read as a question when it builds arrays. All private, all
  references internal to `core.py`. `_check_params_ism` and `_check_params_ntf`
  keep their suffixes, following scikit-learn's `_check_params`, and
  `_fit_integrate_sources` keeps its name.

### Removed

- `_MIN_RESTORE_WEIGHT` and the identifiability floor. Once the cutoff was
  raised to `max(_MIN_RESTORE_WEIGHT, tau)` the restoration became unreachable
  by construction, since `keep` is `D >= tau`. `_mask_from_weights` is now its
  own first line.
- History and derivations from the docstrings of `_polish.py`, `_weighted.py`
  and `_fit_coordinate_descent`, into `DECISIONS.md` and `METHODS.md`.
  `_polish.py` is down from 406 lines to 307.

### Known limits

- A *sparse* matrix whose corruption fills whole rows or columns is missed at
  low rank: 12 replicates in 20 catch nothing at true rank 3, while rank 15 is
  clean. Such corruption inflates the scale the threshold is measured against.
  Raising `target_polish_tau` fixes it.
- On data with no outliers the flag still trims, costing about 20% at rank 3
  and far more at rank 15 -- median 0.1405 against 0.0085 on dense, 1.08
  against 0.0063 on sparse. The cause is which entries are removed, not how
  many: the detector takes the hardest to fit, which at high rank are what the
  finer components explain.

### Documentation

- README: corrected the false-positive figure for 200 planted outliers (60,
  not ~2,500, which was the pre-2.2.1 scale), the claim that polishing ISM's
  preliminary NMF breaks the model, and the clean-data cost, which was given
  without reference to rank.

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
