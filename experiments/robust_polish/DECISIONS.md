# Target Polish: why the code looks like it does

Every choice in `enainem/_polish.py` that is not obvious from reading it, with
the measurement that settled it. `METHODS.md` holds the experiments and their
per-cell results; this file holds the decisions. The source itself carries only
what a reader needs in the moment and points here.

Figures below come from synthetic matrices (120 x 25 unless stated) and from
the PMC study used in the AIH paper, 4893 x 111 across two views, 90.7% and
91.0% zero.

---

## The target, not the loss

A weight `D` in [0, 1] is derived from the residual and the data is pulled
toward its mean where the residual is large:

    DX = avg * (1 - D) + D * X

Ordinary fast-HALS then runs against `DX`. An outlying entry is softened
rather than down-weighted inside the solver, so the Cython kernel is used
unchanged and the Khatri-Rao separation survives. Weights are always computed
against the real `X`, never against `DX`.

## Stage 1 is a detector; its factors are discarded

On column-corrupted data stage 1's own NRMSE is 8.39 -- worse than not fitting
at all -- while its residual *ranking* is perfect. Only the ranking is used:
the final weights are thresholded into a binary mask and the data is refitted
through that mask.

Reusing stage 1's factors as the refit's starting point costs a factor of 30
(columns: 0.0066 warm against 0.0059 cold). The refit starts cold.

## Detector random, refit nndsvd

The two starts are deliberately opposite.

Stage 1 must not start from an SVD of the data it is screening. Through
version 2.2.1 it inherited the estimator's `init`, default `nndsvd`, which is
an SVD of the *corrupted* matrix: over 40 replicates at rank 3 with scattered
outliers that missed outliers in 6 replicates on sparse data and 5 on dense,
falling to 90% caught and costing up to 0.5709 in error. A random start missed
none in 40 of either. The iteration schedule was ruled out first -- 100% at
both 12x40 and 1x200.

The refit is the mirror case and uses `nndsvd`: by then the flagged entries
are masked out, so the SVD is of cleaned data and the objection does not
apply. Random starts give the same accuracy there but are not reproducible.

The flagged entries enter the initializer as NaN, not as zeros, so
`_initialize_ntf` mean-fills them before the SVD. Zero would assert that an
outlier's true value is zero, and entries are flagged for sitting far from the
fit, usually above it. The refit sees the same NaNs, so start and solver agree
on what is missing. Measured either way: identical to four decimals.

## CIM only

`exp(-E^2/sigma^2)` redescends: a grossly outlying entry gets a weight of
order 1e-31 rather than merely a small one, which is what makes the weights
thresholdable at all. Huber's `c/|E|` never approaches zero -- around 1.1e-02
for the same entries -- and leaves no gap to threshold in. L21 is column-wise.
Both were measured and retired; they are reproduced under this folder.

## What outlier removal does to a published multi-view result

`robust=True` is not applied to ISM, so the only route is detect-then-mask:
polish to get a mask, set those entries to NaN, and fit ISM normally, which
supports missing values (`force_all_finite=False`). That composition was run
on 24 Dec 2026 against the PMC study's Table 1, whose bootstrap is recorded in
`enainem/examples/PMC.ipynb`: 100 replicates, components matched on condition
profiles by Hungarian assignment, retained at a reproduction rate of 0.75 or
better. Baseline: components 3 to 8 retained, at 0.97, 0.97, 0.92, 1.00, 1.00
and 0.75; components 1, 2, 9 and 10 not, at 0.52, 0.52, 0.38 and 0.48.

It runs cleanly. 2,438 entries go, 4.91% of the nonzero data, no row is left
without an observation in either view, and all 100 replicates fit without a
failure. What changes is the decomposition.

Cosine similarity between each plain component and its best counterpart in the
polished fit, both fitted on the same rows:

| c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 |
|----|----|----|----|----|----|----|----|----|-----|
|0.80|0.78|0.52|0.69|0.74|0.62|0.61|0.62|0.13|0.72 |

Eight components persist at moderate to good similarity. Two do not, in
opposite ways. **c9 is gone**: its entire row of similarities is at or below
0.13, so no polished component resembles it -- though it was the baseline's
least reliable, reproduced in 38% of replicates and not retained, so it may
have been held up by the entries the detector removed. **c3 is altered**: it
was reproduced in 97% of baseline replicates and retained, and its best match
is 0.52.

Read assigned similarities with care. Hungarian assignment is one-to-one and
forces a partner, so a component whose best match is claimed by another is
pushed onto whatever is left: c3's *assigned* similarity is 0.21, against a
best available of 0.52, because p8 went to c7 at 0.61. Nine of the ten
polished components are some plain component's first choice, so the
decomposition shifts rather than merging or collapsing.

The result does not depend on how the mask was found. Polishing the
concatenated views and polishing each view separately agree to two decimals on
both findings:

| scheme       | discarded | of nonzero | c3   | c9   |
|--------------|-----------|------------|------|------|
| concatenated |     2,438 |      4.91% | 0.52 | 0.13 |
| per view     |     2,577 |      5.19% | 0.52 | 0.13 |

So this is a property of which PMC entries are outliers, not of the detector's
framing.

Two numbers not to compare. The polished fit's relative error, 0.733409
against 0.743792, is scored over 4.91% fewer entries. And the polished arm
retains 7 components against the baseline's 6, but they are not the same
components, so the counts do not measure the same thing.

What this argues: outlier removal on multi-view data is a different analysis
rather than a robustness check on an existing one, and a user who reaches for
it on a published result needs to know the components can change identity.
The ISM guard stays as it is -- this is a composition a user assembles
deliberately, not something the package should do on their behalf.

## Restarts belong to the refit, and its tolerance is its own

The refit is non-convex. Detection can be perfect and the fit still land
badly: over 40 replicates of sparse scattered corruption at rank 3, detection
was 100% with no false positives in every one, while the worst replicate came
out at 0.0795 against a typical 0.0057. It is a basin and not a budget --
raising `max_iter` from 200 to 8000 moves that worst case only to 0.0771.
Five restarts take it to 0.0057, the median.

Selection is sound here and would not be at stage 1. Every restart shares one
mask, so the objective over the kept entries is one objective over one entry
set. At stage 1 each start converges to a different weight field, hence a
different polished target, and a start that flags more data pulls its target
toward the mean and reports a better loss for explaining less. Comparing
refits across different masks fails the same way: more discarded always fits
the remainder better.

Consensus over several stage-1 starts was measured and buys nothing over a
single random one -- identical to four decimals on both scattered cases for
five times the cost -- which is why `n_restarts` governs the refit alone.

The refit's tolerance is `_REFIT_TOL`, not the caller's `tol`. From 1e-6 to
1e-4 costs no accuracy and saves a third of the iterations; at 1e-3 and looser
the restart comparison breaks before any single fit degrades. On PMC the refit
reaches `max_iter` at either tolerance, so there it saves nothing. The
weighted solver is shared with ISM and NTF under missing values, so this is
passed per call rather than changed in the solver.

## The multiplicative refit is retired, on a proper control

The comparison that first retired it changed two things at once -- multiplicative
to masked, and warm start to cold -- and cold starting alone is worth a factor
of 30, so it did not establish what it was taken to. The control was run on
24 Dec 2026 with stage 1's own factors (the solver returns the refit's `B`, so
this needs `return_weights`, whose `B_stage1` exists for it). Median / worst
NRMSE on honest entries, 10 replicates, rank 3, corruption at 12x:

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

The first column also settles that stage 1 remains a detector and not an
estimate: its own factors score 0.0773 to 0.5631, so the refit is doing the
work rather than polishing an answer already present.

## The scale is deliberately generous

`sigma^2` is the mean squared residual, which the outliers themselves inflate.
That is intentional. These residuals are heteroscedastic, so a tight robust
scale reads honest spread as contamination: a MAD scale drops 978 of 2,960
clean entries on scattered corruption, and `median(E^2)/0.4549` gives up to
2,207 false positives with NRMSE up to 251 on cases the mean scale fits to
0.003. Being contaminated is a cheap way to be generous.

The cost of that choice is the one failure the feature still has; see
"contaminated sparse data" below.

## The scale is taken over nonzero entries

On a dense matrix the two entry sets coincide and nothing changes. On a sparse
one it is the difference between working and not: a model reproduces a sea of
structural zeros almost exactly, so including them collapses the mean and a
threshold calibrated against it condemns the real values.

On PMC, 91% zero and no corruption present, the scale over all entries
discards 36.3% of the nonzero data; over nonzero entries, 4.85%. With 200
planted outliers: 2,462 false positives against 54. Detection is 100% either
way. Dense matrices are identical entry for entry, 167 flagged both ways.

## `tau`: 1e-2, exposed, not a function of sparsity

`tau` has about one order of magnitude of usable room. Below 1e-2, detection
of line-filling corruption collapses -- such corruption is partly accommodated
by the model, so its weights land near 1e-3 rather than the 1e-31 of a
scattered outlier. Above it, honest data starts being condemned: at 0.5, 416
of 3,000 clean entries.

Raising the default to 5e-2 was measured and rejected. It does fix
contaminated sparse data (below) -- 12 failures in 20 to none, error 0.4889 to
0.0055 -- and leaves dense corrupted data untouched to four decimals. But on
PMC it discards 1,503 more real entries, 2,427 to 3,930, and multiplies false
positives by 2.5, for no detection gain whatever: PMC catches 100% at every
`tau` tried. The parameter is exposed instead, so anyone who knows they have
heavy structured contamination of a sparse matrix can raise it.

Making `tau` a function of density was considered and is the wrong variable.
What governs the weight an outlier receives is its share of the *live* set,
not the density: PMC has 200 outliers among 49,620 live entries, 0.4%, giving
`E^2/scale` near 250 and a weight of effectively zero; a synthetic case with
360 among 1,800, 20%, gives `E^2/scale` near 5 and a weight of 6.7e-03, right
on the threshold. Density only tracked this in the synthetic generator because
the outlier count was held fixed while the live set shrank. The governing
quantity is the contaminated fraction, which is what cannot be known in
advance.

## No floor, no restore guard

Until 24 Dec 2026 the mask was a threshold plus a floor: a row or column left
with fewer than `2 * n_components` surviving entries had its best-weighted
entries restored, guarded by `_MIN_RESTORE_WEIGHT = 1e-3` so that a line
corrupt throughout stayed empty rather than taking outliers back.

The guard was calibrated against scattered outliers, whose weights land near
1e-31, far below it. Corruption that fills a line lands just *under* `tau` --
measured at 9.65e-03 against `tau` = 1e-2 -- above the guard, so the floor
restored them: `2 * n_components` per corrupted column, 6 at rank 3 and 10 at
rank 5, confirmed exactly, taking the refit from 0.0037 to 0.1237 on sparse
data. On dense data the same corruption produces weights far below 1e-3, the
guard holds, all 24 corrupted columns are emptied, and the dense case works.
That asymmetry was the whole defect.

Raising the cutoff to `max(_MIN_RESTORE_WEIGHT, tau)` fixed it and, in doing
so, made the restoration unreachable by construction: `keep` is `D >= tau`, so
every entry it excludes has `D < tau` and can never clear a cutoff of `tau` or
above. Both parameters were therefore removed and `_mask_from_weights` is its
own first line.

A single `MINIMUM_N_PER_ROW_COLUMN` of 3 without a weight guard was measured
as the alternative and rejected: it restores 3 outliers per corrupted column,
costing dense structured corruption 100% to 98% sensitivity and 0.0067 to
0.0817 at rank 3, while changing nothing on contaminated sparse data.

`n_components` stays in `_mask_from_weights`'s signature for callers and is
unused.

## Dead lines are zeroed

With the floor gone a line can be rejected outright, and the refit then has no
data with which to update its loadings. They kept whatever the initializer
gave them -- and since flagged entries are mean-filled before the SVD, a
wholly rejected line arrived looking average and left with a loading of median
1.33 times a genuine line's on dense data. It reads like an estimate, landing
near 0.6 times such a line's true mean on synthetic data, but carries nothing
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

## Contaminated sparse data: the open failure

Sparse data whose corruption fills whole lines fails at low true rank: 12
replicates in 20 catch nothing at all at true rank 3, at any magnitude, and
the case is clean at true rank 15.

The outliers are not hidden -- their residuals run 1e6 to 1e9 times the clean
ones in every replicate, failures included, and within every replicate the
weakest planted outlier sits at least 112 times above the worst honest entry.
What defeats the threshold is the scale: with the outliers commanding almost
the whole mean squared residual, `E^2/scale` lands near 5 and the weight near
`exp(-5)`, which is 7e-03, against a `tau` of 1e-2. Whether a given replicate
falls above or below depends on how many clean entries happen to be nonzero.
The failure needs the clean data to be fitted very well, which is why it
disappears at rank 15, where honest residuals hold the scale up by themselves.

Raising `tau` fixes it at a cost on PMC that is not worth paying by default;
see above.

### The gap rule, tried and parked

Since the separation within a dataset is at least 112x, a scale-free rule
suggests itself: sort the squared residuals, find the largest multiplicative
jump above the median, cut there if it exceeds some factor, and otherwise trim
nothing. On the grid that produced it, it was close to perfect -- the entries
above the break were exactly the planted outliers, 40 where 40 were planted
and 360 where 3 columns of 120 were, in all 8 corrupted configurations; clean
data broke at 1 or 2 entries with a gap of at most 3.5 against a detection
floor of 112; and end to end it trimmed nothing on clean data while recovering
the ordinary fit exactly, which removed the rank-15 clean-data failure
entirely.

It does not transfer. The 20x constant was calibrated on that grid, whose
corruption was 12x the maximum at up to 12% of entries. Held out, it catches
nothing at 3x magnitude on a 300 x 80 matrix, nothing at 30% corruption, and
-- decisively -- nothing on PMC with 200 planted outliers at 3x, where the
threshold rule catches 100%. Using the gap only to decide *whether* to trim,
with `tau` deciding which entries, fails on the same case, because at 3x on
PMC the gap test finds nothing to begin with.

`fit_polished_coordinate_descent` keeps a `return_weights` flag from this
work: it returns the detector's weight field alongside the mask, and since
`D = exp(-E^2/scale)`, `-log(D)` recovers `E^2/scale`, whose ratios between
entries are free of the scale. It changes nothing when unset and is the first
thing a successor to the threshold would need.

Parked, not refuted: the null calibration it implements is the one thing `tau`
cannot do, and clean data provably wants no trimming. A version whose
threshold is estimated per dataset rather than fixed is the obvious successor.

## Clean data costs accuracy

`robust=True` on data with no outliers still trims, because `tau` is an
absolute threshold on a weight derived from a fitted scale and there is no
test of whether anything stands out at all. At rank 3 that costs about 23% on
dense data, 0.0074 against an ordinary 0.0060. At rank 15 it is severe: median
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

## Isolation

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

## Scope

Reachable from `EnAInem` as `robust=True` since 2.2.0. The public path refuses
tensors: the code handles any number of modes, but no tensor has been tested
and the evidence is matrices only.

`robust=True` is not applied to ISM, which warns and fits without it.
Polishing ISM's preliminary NMF was tried three times and rejected -- not
because it fails, since with the nonzero-entry scale and the nndsvd refit
start it is exactly reproducible at 0.794656 on every seed, but because it
gains nothing: scored on the entries the detector keeps, polished and
unpolished tie at 0.806144 against 0.806482. The headline figure moves from
0.743792 only because a robust fit is then scored on 2,406 entries it was told
to ignore. PMC has no contamination for the feature to find.

## The Cython kernel is kept

Dropping `_update_cdnmf_fast` for the pure-NumPy solver in `_weighted.py` --
which would remove four reaches into scikit-learn internals -- was measured and
rejected. The kernel is faster (1.13x at 4894 x 111 rank 10, up to 2.8x on
small problems), and routing the ISM workflow through the NumPy path changed a
published figure from 0.7438 to 0.8006. The two agree to 9 significant figures
on a single call, so the divergence is in the workflow's repeated reuse of the
solver, not in the kernel. That is not understood and is worth understanding
before anyone revisits this.

## `_SVD_SEED` is not a parameter

The truncated SVD inside `_nndsvd` is iterative and starts from a random
vector, but NNDSVD exists to give a deterministic starting point, so that
vector is an implementation detail rather than a modelling choice. It takes a
fixed seed of its own and ignores the estimator's `random_state`. Exposing it
would offer a knob that varies nothing worth varying: against enAInem 1.3.5 on
a 4894 x 111 two-view problem at rank 10, changing it moved the factors by at
most 1.7e-13 and the relative errors by at most 2.2e-16.

## Reference

Fogel et al., "The Target Polish: a new approach to outlier-resistant
non-negative matrix and tensor factorization".
