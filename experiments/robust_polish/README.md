# robust-polish

Experiment code behind the robust-loss findings of 23 December 2026.
Read HANDOFF.md first, then METHODS.md.

    pipeline.py              the three-step pipeline, with the rationale for
                             each counterintuitive choice in its docstring
    exp1_lts_vs_polish.py    LTS, the three polish losses, oracle, pipeline
    exp2_structure_grid.py   8 generator settings x 2 corruption types
    exp3_rank_magnitude.py   true rank x guessed rank x outlier magnitude
    exp4_missing_values.py   genuine missing data, and the two guard floors

Run from this directory. If enainem is not installed:

    ENAINEM=/path/to/enainem python3 exp1_lts_vs_polish.py

Numbered scripts, 2.3.0 to 2.5.0. Each takes the repository path as its
first argument: `python 19_matrix_design.py ../..`

    01  stage-2 architecture (add `fixed` for the fixed threshold)
    02  restarts and refit tolerance
    04  rank misspecification, fixed threshold and adaptive side by side
    05  threshold sweep, fixed threshold
    06  polish center, mean against median
    07  cost on uncontaminated data
    08 to 17  how the adaptive rule was arrived at (prototypes outside the
              package; 08, 13 and 15 need a copy with the tensor refusal
              lifted)
    19  other rates, magnitudes and shapes, fixed against adaptive
    20  three-way data, solver called directly, and the conditioning diagnostic
    21  sweep of the concentration constant
    22  three-way: entries hidden after masking, and restart agreement
    23  three-way: hide first, fit, judge on the hidden entries
    24  the same on two other designs, cut frozen
    25  three-way through the estimator, on the three designs
    26  three draws of hidden entries per tensor: what a second draw buys,
        and why good fits fail the check
    27  a cold robust fit of the whole tensor against hold-out with warm
        extension
    28  a regular fit on 90% as a test of whether the polish is needed
        (not adopted); cost of holding out
    29  where the error sits in two poor fits that pass the check
    30  the threshold rule on the two three-way designs chosen after it was
        set, fixed threshold against rule
    31  three-way arrays without outliers: the robust fit against the
        ordinary fit, both scored against the generating factors
    32  the ORL face images with 15% of their pixels whitened: ordinary,
        robust and weighted fits; `figure` draws the example of the paper
    33  the start of the second stage by sparsity of the data
    34  time and error of the ordinary, robust and weighted fits on data
        without outliers (matrices, three-way arrays, the ORL images)
    _harness.py  generators and scoring shared by 19 to 34
    _with_tau.py  runs a numbered script with another default threshold
    orl_37x30.npz, orl_README.txt  the ORL (AT&T) face images reduced to
        37 x 30 pixels, and the database's own README with its request
        for credit

Each script prints the table it measures and nothing else. Roughly 1 to 5
minutes each on one core; 32 with the weighted fit takes about 10. The
outputs behind the paper in `paper/target-polish/` are in
`compute-record-2.5.0.md`.

## Known item, before this folder is committed

`pipeline.py` still carries its own copy of the detection and masking logic,
which now also lives in the package (`enainem/_polish.py`). Two copies will
drift. The fix is to delete `pipeline.py`, import `_cim_weights`,
`_mask_from_weights` and `_fit_polished_coordinate_descent` from the package,
and keep only what the package does not ship -- the generators, the scoring,
and `lts()` -- in a `helpers.py`. The call sites in exp2, exp3 and exp4 need
adapting to the package signature, which is why this was not finished on the
night of 23/24 December.

`retired_stage2.py` holds the weighted multiplicative refit that was removed
on 24 Dec 2026, on the precedent of L1: kept outside the package so the
finding that removed it can still be re-run.
