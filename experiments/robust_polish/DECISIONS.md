# Target Polish: why the code looks like it does

Scripts are cited by the numbers given to them on 29 December 2026, when they were renumbered in sequence (old numbers in README.md); 22, 27 and 28 are the old numbers of scripts removed on that date.

Every choice in `enainem/_polish.py` that is not obvious from reading it, with
the measurement that settled it, in the order the method runs. `METHODS.md`
holds the experiments and their per-cell results; this file holds the
decisions. The source itself carries only what a reader needs in the moment
and points here.

Figures come from synthetic matrices (120 x 25 unless stated) and from one
real sparse dataset, referred to below as PMC: 4893 rows x 111 columns across
two views, 90.7% and 91.0% zero, 49,620 nonzero entries. It can also be built
with 4894 rows, one of them all zero, so counts on PMC differ by a few entries
according to which matrix was used; each figure below says which.

## At a glance

| step     | choice                                              | section |
|----------|-----------------------------------------------------|---------|
| target   | soften the data, leave the solver alone             | 1       |
| stage 1  | a detector only; random start; factors discarded    | 2       |
| loss     | CIM, nothing else                                   | 3       |
| scale    | mean squared residual, over nonzero entries         | 4       |
| `tau`    | 1e-2, exposed as `target_polish_tau`                | 5       |
| mask     | `D >= tau`, no floor                                | 6       |
| refit    | masked fast-HALS, cold, from `nndsvd`               | 7       |
| refit    | own tolerance `_REFIT_TOL = 1e-4`; `n_restarts`     | 7       |
| output   | loadings of a fully rejected line are zeroed        | 8       |
| code     | a solver of its own, not a flag in the ordinary one | 9       |
| `tau`    | adaptive: raised on line concentration beyond chance | 11      |
| refit    | a run-away refit is refused, never returned          | 12      |
| scope    | not ISM; tensors through the check of section 13    | 10      |
| scope    | tensors accepted behind a check on held-out entries  | 13      |
| check    | a second draw before refusing; `holdout` as validation | 14      |

---

## 1. The target, not the loss

A weight `D` in [0, 1] is derived from the residual and the data is pulled
toward its mean where the residual is large:

    DX = avg * (1 - D) + D * X

Ordinary fast-HALS then runs against `DX`. An outlying entry is softened
rather than down-weighted inside the solver, so the Cython kernel is used
unchanged and the Khatri-Rao separation survives. Weights are always computed
against the real `X`, never against `DX`.

## 2. Stage 1 is a detector, started at random

**Its factors are discarded.** On column-corrupted data stage 1's own NRMSE is
8.39 -- worse than not fitting at all -- while its residual *ranking* is
perfect. Across the four cases of the table in section 7 its factors score
0.0773 to 0.5631, so the refit does the work and is not polishing an answer
already present. Only the ranking is used: the final weights are thresholded
into a binary mask and the data is refitted through that mask.

**It starts from a random point**, not from the estimator's `init`. Through
version 2.2.0 it inherited `init`, default `nndsvd`, which is an SVD of the
*corrupted* matrix: over 40 replicates at rank 3 with scattered outliers that
missed outliers in 6 replicates on sparse data and 5 on dense, falling to 90%
caught and costing up to 0.5709 in error. A random start missed none in 40 of
either. The iteration schedule was ruled out first -- 100% at both 12x40 and
1x200.

**One start is enough.** Consensus over several stage-1 starts was measured
and buys nothing over a single random one -- identical to four decimals on
both scattered cases for five times the cost. Selecting among starts on their
loss is in any case unsound: each start converges to a different weight field,
hence a different polished target, and a start that flags more data pulls its
target toward the mean and reports a better loss for explaining less.

## 3. CIM only

`exp(-E^2/sigma^2)` redescends: a grossly outlying entry gets a weight of
order 1e-31 rather than merely a small one, which is what makes the weights
thresholdable at all. Huber's `c/|E|` never approaches zero -- around 1.1e-02
for the same entries -- and leaves no gap to threshold in. L21 is column-wise.
Both were measured and retired; they are reproduced under this folder.

## 4. The scale: mean squared residual, over nonzero entries

**It is deliberately generous.** `sigma^2` is the mean squared residual, which
the outliers themselves inflate. That is intentional. These residuals are
heteroscedastic, so a tight robust scale reads honest spread as contamination:
a MAD scale drops 978 of 2,960 clean entries on scattered corruption, and
`median(E^2)/0.4549` gives up to 2,207 false positives with NRMSE up to 251 on
cases the mean scale fits to 0.003. Being contaminated is a cheap way to be
generous. The cost of that choice is the first open question below.

**It is taken over nonzero entries.** On a dense matrix the two entry sets
coincide and nothing changes: 167 entries flagged both ways, identical entry
for entry. On a sparse one it is the difference between working and not: a
model reproduces a sea of structural zeros almost exactly, so including them
collapses the mean and a threshold calibrated against it condemns the real
values. On PMC, with no corruption present, the scale over all entries
discards 36.3% of the nonzero data; over nonzero entries, 4.9%. With 200
planted outliers: 2,462 false positives against 54. Detection is 100% either
way.

## 5. `tau`: 1e-2, exposed, not a function of sparsity

*Superseded in 2.5.0 for matrices, whose default is now 0.1: see section 16.
What follows is the reasoning of 24 December 2026, kept as it was.*

`tau` has about one order of magnitude of usable room. Below 1e-2, detection
of line-filling corruption collapses -- such corruption is partly accommodated
by the model, so its weights land near 1e-3 rather than the 1e-31 of a
scattered outlier. Above it, honest data starts being condemned: at 0.5, 416
of 3,000 clean entries.

Raising the default to 5e-2 was measured and rejected. It does fix
contaminated sparse data (first open question) -- 12 failures in 20 to none,
error 0.4889 to 0.0055 -- and leaves dense corrupted data untouched to four
decimals. But on PMC (4893 rows) it discards 1,503 more real entries
(= 3,930 - 2,427) and multiplies false positives by 2.5, for no detection gain
whatever: PMC catches 100% at every `tau` tried. The parameter is exposed
instead, as `target_polish_tau`, so anyone who knows they have heavy
structured contamination of a sparse matrix can raise it.

Making `tau` a function of density was considered and is the wrong variable.
What governs the weight an outlier receives is its share of the *live* set,
not the density: PMC has 200 outliers among 49,620 live entries, 0.4%, giving
`E^2/scale` near 250 and a weight of effectively zero; a synthetic case with
360 among 1,800, 20%, gives `E^2/scale` near 5 and a weight of 6.7e-03, right
on the threshold. Density only tracked this in the synthetic generator because
the outlier count was held fixed while the live set shrank. The governing
quantity is the contaminated fraction, which is what cannot be known in
advance.

## 6. The mask is a plain threshold

`keep` is `D >= tau` and nothing else. An earlier version added a floor: a row
or column left with fewer than `2 * n_components` surviving entries had its
best-weighted entries restored, behind a guard `_MIN_RESTORE_WEIGHT = 1e-3`.
The guard was calibrated on scattered outliers, whose weights land near 1e-31.
Corruption that fills a line lands just under `tau` -- measured at 9.65e-03 --
which is above the guard, so the floor restored exactly `2 * n_components`
outliers per corrupted column and took the refit from 0.0037 to 0.1237 on
sparse data.

Raising the guard to `tau` fixes that and makes the restoration unreachable:
every excluded entry has `D < tau` and can never clear a cutoff of `tau`. Both
parameters were therefore removed. A fixed floor of 3 entries per line with no
weight guard was measured as the alternative and rejected: it restores 3
outliers per corrupted column, costing dense structured corruption 100% to 98%
sensitivity and 0.0067 to 0.0817 at rank 3, while changing nothing on
contaminated sparse data.

`n_components` stays in `_mask_from_weights`'s signature for callers and is
unused.

## 7. The refit: masked, cold, from `nndsvd`, with its own tolerance

**Masked fast-HALS, not weighted multiplicative rules.** Once the weights are
binary the Khatri-Rao separation survives, so the missing-value solver does
the refit. The multiplicative refit it replaced was first retired on a
comparison that changed two things at once -- multiplicative to masked, and
warm start to cold. The control was then run with stage 1's own factors (the
solver returns the refit's `B`, so this needs `return_weights`, whose
`B_stage1` exists for it). Median / worst NRMSE on honest entries, 10
replicates, rank 3, corruption at 12x:

| data   | kind       | stage 1 alone | masked cold   | mult warm     | mult cold     |
|--------|------------|---------------|---------------|---------------|---------------|
| dense  | scattered  | 0.0773/0.1430 | 0.0061/0.0067 | 0.0127/0.0159 | 0.0725/0.4503 |
| dense  | structured | 0.2646/0.4836 | 0.0060/0.0068 | 0.1993/0.2783 | 0.1997/0.2460 |
| sparse | scattered  | 0.1122/0.5652 | 0.0036/0.0057 | 0.0067/0.5301 | 0.1734/0.6764 |
| sparse | structured | 0.5631/0.6999 | 0.0824/0.4296 | 0.5586/0.6738 | 0.4191/0.6257 |

Masked cold wins every case, by 2x to 33x. Multiplicative warm on dense
structured gives 0.1993 against the 0.2001 that retired it, so that figure was
what the refit does and not an artifact of stage 1's defects at the time. Cold
starting makes multiplicative worse, the reverse of the masked refit, and it is
in any case slow per unit of progress, which is why warm was the fair test.

**It starts cold.** Reusing stage 1's factors as the starting point costs a
factor of 30: from the identical mask at round 1, 0.2862 warm against 0.0090
cold (31.8x). The overall figures on columns are closer, 0.0066 warm against
0.0059 cold, but only 60% of warm replicates are good against 95% of cold.

**It starts from `nndsvd` of the masked data**, the mirror of stage 1: by then
the flagged entries are masked out, so the SVD is of cleaned data and the
objection of section 2 does not apply. Random starts give the same accuracy
there but are not reproducible. The flagged entries enter the initializer as
NaN, not as zeros, so `_initialize_ntf` mean-fills them before the SVD. Zero
would assert that an outlier's true value is zero, and entries are flagged for
sitting far from the fit, usually above it. The refit sees the same NaNs, so
start and solver agree on what is missing. Measured either way: identical to
four decimals.

**Its tolerance is `_REFIT_TOL`, not the caller's `tol`.** From 1e-6 to 1e-4
costs no accuracy and saves a third of the iterations; at 1e-3 and looser the
restart comparison breaks before any single fit degrades. On PMC the refit
reaches `max_iter` at either tolerance, so there it saves nothing. The
weighted solver is shared with ISM and NTF under missing values, so this is
passed per call rather than changed in the solver.

**Restarts (`n_restarts`) belong here.** The refit is non-convex. Detection
can be perfect and the fit still land badly: over 40 replicates of sparse
scattered corruption at rank 3, detection was 100% with no false positives in
every one, while the worst replicate came out at 0.0795 against a typical
0.0057. It is a basin and not a budget -- raising `max_iter` from 200 to 8000
moves that worst case only to 0.0771. Five restarts take it to 0.0057, the
median. Selection is sound here because every restart shares one mask, so the
objective over the kept entries is one objective over one entry set. Comparing
refits across different masks would fail as in section 2: more discarded
always fits the remainder better.

## 8. Dead lines are zeroed

With no floor a line can be rejected outright, and the refit then has no data
with which to update its loadings. They kept whatever the initializer gave
them -- and since flagged entries are mean-filled before the SVD, a wholly
rejected line arrived looking average and left with a loading of median 1.33
times a genuine line's on dense data. It reads like an estimate, landing near
0.6 times such a line's true mean on synthetic data, but carries nothing
specific to the line, every entry of which was discarded: it is the global mean
refracted through the SVD, and on data whose lines differ in level it would be
arbitrary.

Zeroing cannot disturb anything else. Entry (i, j) of the reconstruction sums
`W[i, k] H[j, k]` over k, so a dead line's loadings enter only its own
reconstruction -- measured at exactly 0.00e+00 difference on every honest
entry, dense and sparse. It is applied after the refit, never to its start:
zeroing the start changes the trajectory and lands on an equivalent
factorization with a different `W`/`H` normalization.

Dead rows have never been produced in testing -- 0 across roughly 1,200
replicates -- because emptying a row requires every measurement of one
observation to be an outlier. Dead columns occur whenever corruption is
column-wise. ISM separately refuses an observation with no observed value in a
view, which is the degenerate case there.

## 9. Isolation

This is a complete solver in its own right, deliberately duplicating the HALS
loop of `_fit_coordinate_descent` rather than threading a flag through it. In
1.x the two were interleaved and neither was easy to read. The cost is one
copy of a loop; the benefit is that the ordinary path contains no polish code
at all.

The missing-value branch of stage 1 is separate from the complete-data branch
for the same reason. It uses `nan*` for the global quantities, keeps NaN
wherever `X` has it so nothing is invented for an unmeasured entry, and runs
the missing-value fast-HALS, which costs 1.35x to 2.15x more on complete data
-- which is why complete data does not take that path.

## 10. Scope: not ISM

Reachable from `EnAInem` as `robust=True`. Matrices are fitted directly;
tensors go through the check of section 13 (2.3.0).

`robust=True` is not applied to ISM, which warns and fits without it. Outlier
removal on multi-view data is a composition the user assembles: polish the
concatenated views for a mask, set the flagged entries to NaN, and fit ISM
with `force_all_finite=False`. A first run of that composition on PMC changed
which components come out, so it is a different analysis rather than a
robustness check on an existing one, and the guard stays as it is: this is
something a user does deliberately, not something the package should do on
their behalf. That work is ongoing and is kept with the PMC project, not here.

Polishing ISM's preliminary NMF -- the one fit in ISM that sees the views as a
matrix -- was tried and rejected. It does not fail: with the nonzero-entry
scale and the `nndsvd` refit start it is exactly reproducible, at 0.794656 on
every seed. It gains nothing: scored on the entries the detector keeps,
polished and unpolished tie at 0.806144 against 0.806482. The headline figure
moves from 0.743792 only because a robust fit is then scored on 2,406 entries
it was told to ignore. PMC has no contamination for the feature to find.

---

## 11. The threshold adapts (2.3.0)

**Decision.** `adaptive_tau=True` by default. Starting from
`target_polish_tau`, the threshold climbs the ladder 1, 2, 3, 5, 10, 20, 30,
50 times that value, never above 0.5 and never masking more than half the
observed entries. A rung is accepted when it has more concentrated fibers
than the last AND that count is beyond chance, or when nothing at all is
flagged. A fiber is concentrated when at least 90% of its observed entries
are flagged; fibers with fewer than 10 observed entries are not counted.
Once the mask is settled, a concentrated fiber is flagged whole, again only
when the count is beyond chance. `tau_` reports the threshold used.

**Why.** The fixed threshold fails silently on line-wise corruption of
sparse data (open question 1). Line-wise corruption, once detected,
concentrates the mask onto lines; over-trimming does not. The weights do not
depend on the threshold, so the ladder costs no further fit.

**Each part answers a measured failure** (`07_matrix_design.py`, 20
replicates per cell, 120 x 25, rank 3 unless stated):

- *Chance and the minimum length.* Without them the rule left its first rung
  on clean data with a short mode: 3, 8 and 13 fits of 20 on 600 x 5,
  1000 x 3 and 1500 x 2. A row of 2 entries is wholly flagged too easily.
  The chance test alone was not enough (flags cluster by row, so they are
  not uniformly scattered); with the minimum length the rule moves in 0 of
  60. "Beyond chance" is a Poisson tail below 0.01 against the count
  expected if the flagged entries were scattered at random.
- *The longer ladder.* Stopping at 10 times the base left 6 corrupted
  columns of 25 partly kept: at 24% contamination the worst error was 0.15
  dense and 0.64 sparse. With the ladder to 0.5 detection is complete.
- *Flagging the line whole.* A threshold leaves a few entries of a corrupted
  line behind. They are outliers, and they are all that determines that
  line's loadings. Before: detection incomplete in 6 of 20 at sparse/column
  12%, worst error 0.52. After: complete, worst 0.0050.

**Result**, fixed threshold against adaptive (blind = caught nothing):

| cell | fixed: blind, worst NRMSE | adaptive: blind, min caught, worst NRMSE |
|---|---|---|
| sparse / column 12% | 8, 0.4641 (1 refused) | 0, 100%, 0.0050 |
| dense / column 24% | 20, 0.3301 | 0, 100%, 0.0080 |
| sparse / column 24% | 20, 0.5136 | 0, 100%, 0.0049 |
| sparse / column 3x, 6x, 20x | 7, 8, 8; 0.46 | 0, 100%, 0.0050 |
| scattered, dense column 12%, rank 15 | 0 | identical to fixed |
| clean, 4 cells and 3 short-mode shapes | | threshold does not move |

No fit is refused under the adaptive rule in this design, and no honest
entry is flagged in a contaminated cell.

**On designs chosen afterwards** (`15`, 2.4.0). The rule, unchanged, on the
two three-way designs of `11`, 10 replicates per cell. Fixed threshold:
sparse arrays corrupted along fibers are missed entirely in 10 of 10 at both
ranks of design A and 2 of 10 at rank 4 of design B, a slice in 2 of 10 at
rank 3 of design A. With the rule: no blind fit; detection complete in every
contaminated cell of B and in all but the two sparse fiber cells of A
(smallest share 91% and 95%); no honest entry of a contaminated array
flagged. Against it: on arrays without outliers the rule leaves its first
rung in 1 of 40 fits of A and 3 of 40 of B, all dense, flagging up to 1,808
honest entries against 1,517. It does so in 0 of 60 on the design it was set
on, so "does not move on clean data" holds there and not in general.

**Limits.** Tried only on generated data and one real table, on which the
threshold does not move. The constants (0.90, 10 entries, 0.01, the ladder)
were set on the matrix design; `09_kappa_sweep.py` sweeps the first.

## 12. A run-away refit is refused (2.3.0)

**Decision.** A refit whose reconstruction peaks above 10 times the largest
observed value, or is not finite, is never a candidate. If every planned
start runs away the solver takes up to 8 more, then raises
`DivergedFitError`. The estimator still sets `outliers_`, `used_`, `tau_`.

**Why.** On clean dense data at rank 3, 1 fit in 20 returned a
reconstruction peaking at 100 times the data, NRMSE 33.7 against a median
of 0.0074, with nothing to mark it. With the guard the worst case is 0.0088.

**What a run-away is.** Not arithmetic: the two forms of the masked solver
give the same run-aways. A component moves onto masked cells of a line,
where nothing constrains it. In the fits examined the loading behind the
peak had 2e-6 to 3e-5 of its curvature on the kept entries.

**Why refuse, and not return the least bad.** Neither the residual on the
kept entries nor the peak ranks run-aways: the first prefers the one that
overfits hardest, the second the one that underfits. In one replicate the
smallest peak (11x) belonged to the fit with the largest honest error
(0.2560), where seven of the other eight were below 0.031.

**Related fix in `_weighted.py`.** A loading that no kept entry determines
has a denominator that is the rounding of a difference. It is now left
alone (`_DEAD`). On three-way data with a fully masked slice this was the
source of non-finite fits.

## 13. Tensors: accepted behind a check on held-out entries (2.3.0)

*Changed in 2.5.0: the check is made on request only, with a cut the user
sets (`holdout`, `holdout_cut`): see section 16.*

**Decision.** Under `robust=True` a tensor is not fitted directly. 10% of
its observed entries are hidden at random before anything else; the robust
fit (detector, mask, refit) runs on the other 90%; the hidden entries are
flagged by the detector's own rule (weight below the threshold used, or a
fiber whose training entries were all masked); and the fit is judged by its
relative error on the hidden entries that are not flagged. Above 0.05 the
estimator raises `UnverifiedFitError`. Otherwise the fit is extended to all
entries from a warm start. `holdout_error_` holds the error. Matrices are
fitted as before, without this step.

**Why a check is needed.** With sections 11 and 12 in place, the solver
called directly on 160 three-way fits (`08_three_way.py`, 40 x 25 x 12)
gives 148 fits below an NRMSE of 0.1 and 12 between 0.1 and 1, all 12 on
sparse data, none non-finite. Nothing marks the 12.

**What does not identify them** (`08`, `22`): the residual on the kept
entries; the share of a loading's curvature carried by the kept entries
(which does mark the matrix run-aways of section 12); entries hidden AFTER
the mask is built (1 poor fit of 12 caught without refusing a good one);
agreement between restarts (flags all 12, and 48 of 68 good sparse fits).

**Why hiding first works.** The poor fits are wrong where the mask is.
Entries hidden after masking are never there; entries hidden before
detection include some the detector would have removed.

**Evidence.** The cut of 0.05 was read off 157 fits (`10`, replicates 0 to
9), then frozen and run on replicates 10 to 19 and on two other designs
fixed beforehand (`11`): another shape and ranks, and another generator,
noise level and outlier magnitude. Over those 640 fits: 34 poor fits, 33
refused, 1 accepted (error 0.125); 51 of 593 good fits refused, all sparse.

Through the estimator, whose random split differs (`12`, 640 fits), as of
2.3.0, with a single draw (section 14 gives the counts with two):

| design | run-away | unverified | accepted good | accepted poor |
|---|---|---|---|---|
| 40 x 25 x 12, ranks 3, 15, 20 replicates | 6 | 58 | 255 | 1 (0.29) |
| 60 x 30 x 20, ranks 3, 10 | 6 | 26 | 127 | 1 (0.83) |
| 25 x 40 x 15, ranks 4, 8, other generator | 0 | 2 | 158 | 0 |

Every dense fit, 320 of 320, is accepted and good. All refusals and both
accepted poor fits are on sparse data.

**Limits.** An accepted fit was good in 540 of 542 cases, not in all. Both
failures are sparse tensors corrupted along fibers at rank 3, where the
detector left a few outliers in (99% and 98% caught); one is severe. The
verdict depends on the random split: the same two designs gave no accepted
poor fit under the split of script 11. Sparse tensors are refused often,
including sound fits: 58 + 6 of 160 in the first design. Generated data
only.

## 14. A second draw, and `holdout` as validation (2.4.0)

**Decisions.**

1. A robust tensor fit that fails its check is checked once more, on a
   second random draw of hidden entries, each draw a complete cold robust
   fit on its own 90%. It is refused only if both fail (`_SPLITS = 2`). A
   fit accepted on its first draw is what 2.3.0 returned.
2. New parameter `holdout`: False, True (10%) or a share in (0, 0.5]. The
   regular fit, or the robust fit of a matrix, is made on the entries that
   are not hidden, its relative error on the hidden ones goes to
   `holdout_error_`, and it continues on all entries from where it stands.
   The error is reported and nothing is refused on it. A robust tensor fit
   keeps its check at 10% when `holdout` is False.
3. `robust=True` stays unconditional. Skipping the Target Polish when a
   regular fit predicts the hidden entries well was measured and rejected.

**Why a second draw** (`13`, 320 tensors, three draws each). The verdict
depends on the draw: 229 tensors pass all three draws, 29 none, and 62, all
sparse, pass some and fail others.

| draws tried | accepted | of which poor | refused |
|---|---|---|---|
| 1 (2.3.0) | 259 | 1 | 61 |
| up to 2 | 272 | 1 | 48 |
| up to 3 | 291 | 2 | 29 |

Of the 32 fits a third draw recovers, 17 have a final NRMSE below 0.02, 14
between 0.02 and 0.1, 1 is poor. Two draws take the gain that came with no
further poor fit. Requiring 2 of 3 draws to pass accepts 258 with no poor
fit and refuses 62: nothing recovered, at three times the cost.

Through the estimator (`12`, 640 fits), with two draws:

| design | run-away | unverified | accepted good | accepted poor |
|---|---|---|---|---|
| 40 x 25 x 12, ranks 3, 15, 20 replicates | 4 | 36 | 279 | 1 (0.29) |
| 60 x 30 x 20, ranks 3, 10 | 4 | 16 | 139 | 1 (0.83) |
| 25 x 40 x 15, ranks 4, 8, other generator | 0 | 0 | 160 | 0 |

Refusals fall from 98 to 60 of 640; the two accepted poor fits are the same
two; an accepted fit is good in 578 of 580 cases.

**What does not explain the refusals of good fits** (`13`).

- Outliers among the hidden entries. Of the 38 good fits refused on the
  first draw, none had a planted outlier left among the scored entries, and
  removing the planted outliers from the score brought none under the cut.
  13 of the 38 are tensors without any outlier.
- Lines emptied by the draw. Among the 62 tensors whose draws disagree, the
  passing draws have fewer emptied lines in 28, more in 29; choosing the
  draw with the fewest before fitting accepts 256 against 259 for the first
  draw.

What the refusals are: all 38 on sparse tensors; 30 have a final NRMSE
between 0.02 and 0.1, which the 0.1 used here to call a fit good is lenient
about; 8 are below 0.02. The check scores the fit on 90%, and what is
returned is its warm extension to all entries, which can be better.

**A cold fit of the whole tensor is not better** (`27`, same 320 tensors).
Cold on every entry: 292 good, 28 poor, no run-away. Hold-out with warm
extension, before the check decides: 296 good, 18 poor, 6 run-away. The two
disagree on 26 tensors, the warm route being the good one in 17. Both flag
the same entries: with outliers present, no honest entry masked and no
outlier missed by either; without, the same honest tail trimmed (medians of
536 against 541 entries on dense tensors, 118 against 114 on sparse). Agreement between the two solutions
is not a usable gate: above 0.10 it marks only poor solutions, but 20 of
35, and added to the check it removes 8 good fits and no poor one.

**The blind spot.** The check scores the fit on hidden entries the
detector's rule does not flag. It therefore verifies that the fit
generalizes to entries of the kind that were kept, never the decision to
discard. On a tensor without outliers the detector trims the largest honest
values: the median number of honest entries masked is 0 in every cell with
outliers, and 536 (dense) and 118 (sparse) without (`27`). Dense tensors do
not suffer from it. On a sparse one the refit can then be wrong about what
was removed (`14`): two poor fits that passed had a relative error of 0.04
and 0.01 on the entries kept and 0.74 and 0.32 on the 0.8% and 1.5% masked,
which carry 95% and 100% of the squared error; in the first, 6 flagged
entries of 1,243 hidden separate a score of 0.039 from 0.409. More draws do
not help, and neither does fitting the whole tensor cold. Open.

**Why the Target Polish is not made conditional** (`28`). The idea: fit
regularly on 90%, score on all hidden entries, and skip the polish when
they are predicted well, which would remove the blind spot at its source.
Scattered and fiber outliers fail that test at every magnitude and count
tried, 5 outliers in 12,000 entries included (lowest error 0.33, against
0.025 at most for a clean dense tensor). A contaminated slice or column
passes it: it is a rank-one pattern that the regular fit reproduces, so its
hidden entries are predicted. 233 of 240 contaminated-slice tensors and 179
of 640 contaminated-column matrices pass. Scoring line by line and taking
the median closes it on dense data and leaves 13 of 480 tensors and 12 of
800 matrices, all with outliers at 3 or 6 times the maximum and nearly all
with a poor regular fit. The polish handles those cases without a miss, so
the conditional rule would trade a rare failure for a regression.

**Cost of `holdout`** (`28`). The fit on 90% takes about 9 times a regular
fit at rank 15 (543 against 62 ms on a dense 40 x 25 x 12): with entries
hidden the masked solver replaces fast HALS. The continuation on all entries is not
shortened by the warm start in this design, where both reach `max_iter`.

**Limits.** One tensor shape for sections on draws, cold against warm and
the blind spot; generated data only; the cut of 0.05 was not re-tuned.

## 15. Three-way arrays without outliers (26 Dec 2026, on 2.4.0)

Question: when nothing is wrong with the data, does `robust=True` return what
the ordinary fit returns? `16_clean_arrays.py`: the three tensor designs
without corruption, 20 replicates per cell, each array fitted with and
without `robust=True`, both scored against the generating factors (smallest
matched similarity of a component, product of cosines over the modes).

- **Dense, 120 arrays:** no refusal; both fits score 1.00 in every replicate.
  Robust sets aside 3.6% to 5.1% of the entries (median); NRMSE 0.008 against
  0.005 at the lower rank of designs O and A, about equal at the higher rank.
  Unlike matrices at a generous rank (section 12), there is no cost.
- **Sparse, 120 arrays:** 28 refused, all by the held-out check, none
  run-away. Of the 92 accepted: 75 as close to the truth as the ordinary fit
  (within 0.05), 13 closer, 4 further. The 4 are at rank 15 of design O, where
  neither fit recovers the truth (median score 0.01 and 0.00).
- **The ordinary fit is itself poor (score below 0.9) on 30 of the 120 sparse
  arrays** (20 in O, 7 in A, 3 in B); the 13 "closer" are among them. From a
  random start (`init="random"`) it is poor in 57, so the NNDSVD start is not
  the cause. Why the robust fit does better on those 13 is not established.

Per design and density (refused; closer / same / further; ordinary poor):
O dense 0; 0/40/0; 0.  O sparse 13; 6/17/4; 20.
A dense 0; 0/40/0; 0.  A sparse 15; 4/21/0; 7.
B dense 0; 0/40/0; 0.  B sparse 0; 3/37/0; 3.

## 16. Version 2.5.0 (26 and 27 December 2026)

Four decisions, each with the measurement behind it. Outputs are in
`compute-record-2.5.0.md`.

**The default threshold depends on the number of modes: 0.1 for a matrix,
0.01 for three modes or more.** The threshold is the share of outliers the
detector tolerates. With a share `f` of the entries at residual `r` and the
rest well fitted, the scale is `s2 = f r^2`, so the outliers' weight is
`exp(-1/f)` whatever `r`; they fall below `tau` only if
`f < 1 / log(1/tau)`: 22% at 0.01, 43% at 0.1. Unequal outliers are caught at
a smaller share. On the ORL images with 15% of the pixels whitened (`17`),
0.01 sets aside 53 to 56% of them (RRE 0.338 and 0.171) and 0.1 all of the
blocks and 94% of the scattered ones (RRE 0.135 and 0.131). The price on
matrices without outliers (`06`): 226 entries set aside against 145 (dense),
102 against 65 (sparse); at rank 15 the error is 11 and 32 times the ordinary
fit's from 0.1, against 5.7 and 18 from 0.01. For tensors 0.01 is kept: from
0.1 the rule raises the threshold in 33 of 80 fits of designs 2 and 3 without
outliers (16 of 40 and 17 of 40), against 4 of 80 from 0.01 (`15`).

**`init` sets the start of the second stage; `"nndsvda"` added; the default
stays `"nndsvd"`.** Stage 1 still starts at random. On matrices with a share
of zeroed factor entries from none to 0.9 (`18`), the three starts give the
same median error at rank 3; NNDSVD gives no poor fit in any of 28
conditions, NNDSVD with filled zeros 1 of 20 in one, a random start 1 to 4 of
20 in four, all on the sparsest data. On the ORL images the error does not
depend on the start but the clustering of the loadings does (accuracy 0.71
from `"nndsvda"` against 0.45 from `"nndsvd"` on the uncorrupted images).

**The second stage fills in the masked entries, for matrices only.** Above
15% masked, a matrix is refitted by alternating a fill of the masked entries
with the current fit and ordinary fast-HALS sweeps (limit 200 sweeps). Same
loss, same solution; a sweep costs 4.3 ms against 112 ms on a 1110 x 400
matrix at rank 40 with 16% masked. Not for tensors: the same solution needed
265 to 720 sweeps in 9 of 10 arrays tried and over 2,000 in one, and at 200
sweeps one fit was accepted with wrong factors. A version with a limit of
5 x `max_iter` and a fallback to the exact solver was tested and not adopted:
26 fewer good tensor fits accepted (552 against 578) and the ORL fits 2 to 3
times slower.

**`holdout_cut`: the check is on request, with a cut the user sets, the same
for every array and fit.** A fixed cut of 0.05 refuses every sound fit of a
design with 30% noise (154 of 154). A cut on the ratio of the error on
hidden entries to the error on kept entries was tried and not adopted: it
accepts 22 of 30 poor fits. On matrices the error on hidden entries is a
poor signal (of 226 fits, 102 are above 0.05 and 59 of those are sound), and
holding entries out costs the fast first stage (19 to 23 s instead of 1.5 s
on the ORL images). So nothing is held out unless asked, `holdout_cut`
requires `holdout`, and the check is recommended for robust fits of sparse
arrays of three modes or more.

**Time on data without outliers (`19`).** The Target Polish fit takes 3 to 15
times as long as an ordinary fit on matrices (the ORL images included) and 4
to 13 times on three-way arrays; a weighted fit by multiplicative updates,
written for the comparison and not tuned, 38 to 177 and 76 to 550 times. On
the uncorrupted ORL images the relative error is 0.123 (ordinary), 0.159
(Target Polish) and 0.170 (weighted).

## Outside `_polish.py`

### The Cython kernel is kept

Dropping `_update_cdnmf_fast` for the pure-NumPy solver in `_weighted.py` --
which would remove four reaches into scikit-learn internals -- was measured and
rejected. The kernel is faster (1.13x at 4894 x 111 rank 10, up to 2.8x on
small problems), and routing the ISM workflow through the NumPy path changed a
reference figure; see the third open question.

### `_SVD_SEED` is not a parameter

The truncated SVD inside `_nndsvd` is iterative and starts from a random
vector, but NNDSVD exists to give a deterministic starting point, so that
vector is an implementation detail rather than a modelling choice. It takes a
fixed seed of its own and ignores the estimator's `random_state`. Exposing it
would offer a knob that varies nothing worth varying: against enAInem 1.3.5 on
a 4894 x 111 two-view problem at rank 10, changing it moved the factors by at
most 1.7e-13 and the relative errors by at most 2.2e-16.

### Partial penalties: the scale of unpenalized modes is pinned

Regularization (`alpha`, one value per mode) adds to the loss, for each
penalized mode, an L1 or L2 term on its factor. A factorization has a free
scale: multiply one mode's factor by 10 and divide another's by 10, and the
reconstruction is unchanged. If one mode is penalized and another is not, the
solver can therefore shrink the first and grow the second at no cost to the
fit, and the penalty fades. Measured on a 30 x 20 x 10 tensor of rank 3 whose
mode-1 factor has 53 zeros among 90 entries, with L1 on mode 1 alone at
`alpha` 0.01, zeros found in mode 1 and L1 norm of the first two factors:

| iterations | zeros, free scale | norms, free scale | zeros, pinned | norms, pinned |
|------------|-------------------|-------------------|---------------|---------------|
|         20 |                35 |      88.3 /    76.6 |          47 | 132.1 / 41.4 |
|        200 |                25 |      53.6 /   167.9 |          53 | 132.1 / 41.4 |
|      2,000 |                 5 |      18.8 /  1597.9 |          53 | 132.1 / 41.4 |
|     20,000 |                 2 |       3.1 / 32808.3 |          53 | 132.1 / 41.4 |

With the scale free the answer depends on when the solver stops. So after
each update of an unpenalized mode its columns are brought back to a fixed
length -- root mean square equal to the value the initial normalization uses
-- and a penalized mode takes the factor (`_pin_scale`). The reconstruction
and the Gram buffer are unchanged by that pair of rescalings, which is why it
is applied after the buffer is refreshed and not before. This is the usual
convention of sparse coding: the dictionary is normalized, the codes carry
the penalty.

Three consequences.

The stopping rule changes for such a fit. At the solution the update of an
unpenalized mode still moves it along its own direction, to be pulled back by
the pinning, so the projected gradient does not vanish and the usual
criterion never fires: every fit ran to `max_iter`. The change of the factors
over a sweep is monitored instead, scaled by its value at the first sweep and
compared with the same `tol`. The fit above then stops at 37 iterations.

Nothing changes otherwise. With no penalty, or with one on every updated
mode, there is nothing to pin and the code path is the previous one.

A penalty on every mode is well posed but slow: 8,445 iterations at `tol`
1e-6 on the same tensor, against 37 for the penalty on mode 1 alone, because
the scale between penalized modes settles only through alternating updates.
Balancing it in closed form is the obvious improvement and has not been done.

The strength behaves as a tuning constant should. At 0.001, 0.003, 0.01,
0.03, 0.1 and 0.3 the fit finds 3, 13, 53, 53, 54 and 61 zeros, of which
3, 13, 53, 53, 53 and 53 are true; relative error goes from 0.0030 to 0.0512.
With 10% of the entries missing, 0.01 again finds the 53 and no other.

The penalty on a mode is scaled by the product of the sizes of the other
modes, the number of entries each of its rows explains, as scikit-learn
scales the penalty on W by the number of columns. Re-run:
`experiments/regularization/partial_penalty.py`.

---

## Open questions

### 1. Contaminated sparse data is missed at low rank

*Addressed in 2.3.0 by the adaptive threshold, section 11. What follows
describes the fixed threshold, `adaptive_tau=False`.*

Sparse data whose corruption fills whole lines fails at low true rank: 12
replicates in 20 catch nothing at all at true rank 3, at any magnitude, and
the case is clean at true rank 15.

The outliers are not hidden -- their residuals run 1e6 to 1e9 times the clean
ones in every replicate, failures included, and within every replicate the
weakest planted outlier sits at least 112 times above the worst honest entry.
What defeats the threshold is the scale of section 4: with the outliers
commanding almost the whole mean squared residual, `E^2/scale` lands near 5
and the weight near `exp(-5)`, which is 7e-03, against a `tau` of 1e-2. Whether
a given replicate falls above or below depends on how many clean entries
happen to be nonzero. The failure needs the clean data to be fitted very well,
which is why it disappears at rank 15, where honest residuals hold the scale
up by themselves.

Raising `tau` fixes it at a cost on PMC that is not worth paying by default
(section 5).

**The gap rule, tried and parked.** Since the separation within a dataset is
at least 112x, a scale-free rule suggests itself: sort the squared residuals,
find the largest multiplicative jump above the median, cut there if it exceeds
some factor, and otherwise trim nothing. On the grid that produced it, it was
close to perfect -- the entries above the break were exactly the planted
outliers, 40 where 40 were planted and 360 where 3 columns of 120 were, in all
8 corrupted configurations; clean data broke at 1 or 2 entries with a gap of
at most 3.5 against a detection floor of 112; and end to end it trimmed
nothing on clean data while recovering the ordinary fit exactly, which removed
the rank-15 clean-data failure (second open question) entirely.

It does not transfer. The 20x constant was calibrated on that grid, whose
corruption was 12x the maximum at up to 12% of entries. Held out, it catches
nothing at 3x magnitude on a 300 x 80 matrix, nothing at 30% corruption, and
-- decisively -- nothing on PMC with 200 planted outliers at 3x, where the
threshold rule catches 100%. Using the gap only to decide *whether* to trim,
with `tau` deciding which entries, fails on the same case, because at 3x on
PMC the gap test finds nothing to begin with.

Parked, not refuted: the null calibration it implements is the one thing `tau`
cannot do, and clean data provably wants no trimming. A version whose
threshold is estimated per dataset rather than fixed is the obvious successor.
`_fit_polished_coordinate_descent` keeps a `return_weights` flag for it: it
returns the detector's weight field alongside the mask, and since
`D = exp(-E^2/scale)`, `-log(D)` recovers `E^2/scale`, whose ratios between
entries are free of the scale.

### 2. Clean data costs accuracy

`robust=True` on data with no outliers still trims, because `tau` is an
absolute threshold on a weight derived from a fitted scale and there is no
test of whether anything stands out at all. At rank 3 that costs about 21% on
dense data, 0.0074 against an ordinary 0.0061. At rank 15 it is severe: median
0.1405 against 0.0085 on dense, 1.0809 against 0.0063 on sparse.

Diagnosed, in three parts. Quantity is not the cause -- masking the same
number of entries at random costs almost nothing, 0.0115 against 0.0085. The
refit's basin is part of it: five restarts chosen on the masked objective
recover 0.1405 to 0.0548 and 1.0809 to 0.2016. The residue is *which* entries,
and it is the larger term: same count, random against detector-chosen, 0.0115
against 0.0548. The detector removes the hardest-to-fit entries, which at high
rank are exactly the ones the finer components exist to explain; removing them
leaves those components unconstrained, and the removed entries -- which are
scored -- then cannot be predicted. It is self-fulfilling.

A user who switches the flag on without knowing whether their data has
outliers is the one this hurts.

### 3. The NumPy solver changes an ISM result

Routing the ISM workflow through the pure-NumPy solver in `_weighted.py`
instead of the Cython kernel changed a reference figure from 0.7438 to 0.8006.
The two agree to 9 significant figures on a single call, so the divergence is
in the workflow's repeated reuse of the solver, not in the kernel. That is not
understood and is worth understanding before anyone revisits the kernel.

## Reference

Fogel et al., "The Target Polish: a new approach to outlier-resistant
non-negative matrix and tensor factorization", arXiv:2507.10484v3 [cs.LG],
22 Aug 2025.
