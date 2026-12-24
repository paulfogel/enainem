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

Each script prints the table it measures and nothing else. Roughly 1 to 2
minutes each on one core.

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
