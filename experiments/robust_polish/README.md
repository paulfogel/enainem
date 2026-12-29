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
first argument: `python 07_matrix_design.py ../..`
The scripts were renumbered in sequence on 29 December 2026, after 13 scripts
of earlier forms of the method were removed (old numbers 08 to 17, 22, 27 and
28; they are in the git history, versions 2.3.0 and 2.4.0, and what was
learned from them is in DECISIONS.md). The compute records and the documents
use the new numbers; where they mention 22, 27 or 28, these are the old
numbers of removed scripts. Old number to new number:

    01 to 01,  02 to 02,  04 to 03,  05 to 04,  06 to 05,  07 to 06
    19 to 07,  20 to 08,  21 to 09,  23 to 10,  24 to 11,  25 to 12
    26 to 13,  29 to 14,  30 to 15,  31 to 16,  32 to 17,  33 to 18
    34 to 19,  35 to 20,  36 to 21

    01  stage-2 architecture (add `fixed` for the fixed threshold)
    02  restarts and refit tolerance
    03  rank misspecification, fixed threshold and adaptive side by side
    04  threshold sweep, fixed threshold
    05  polish center, mean against median
    06  cost on uncontaminated data
    07  other rates, magnitudes and shapes, fixed against adaptive
    08  three-way data, solver called directly, and the conditioning diagnostic
    09  sweep of the concentration constant
    10  three-way: hide first, fit, judge on the hidden entries
    11  the same on two other designs, cut frozen
    12  three-way through the estimator, on the three designs
    13  three draws of hidden entries per tensor: what a second draw buys,
        and why good fits fail the check
    14  where the error sits in two poor fits that pass the check
    15  the threshold rule on the two three-way designs chosen after it was
        set, fixed threshold against rule
    16  three-way arrays without outliers: the robust fit against the
        ordinary fit, both scored against the generating factors
    17  the ORL face images with 15% of their pixels whitened: ordinary,
        robust and weighted fits; `figure` draws the example of the paper
    18  the start of the second stage by sparsity of the data
    19  time and error of the ordinary, robust and weighted fits on data
        without outliers (matrices, three-way arrays, the ORL images)
    20  the polished target against the usual blend with the current fit,
        as first stages
    21  why the threshold rule raises the threshold on arrays without
        outliers; a matrix against an array with the same entries
    _harness.py  generators and scoring shared by 07 to 21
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
