"""Does detection depend on the rank you give it, and on how big the outliers are?

The question the whole evening was really about.  Detection only -- no NRMSE,
since the point is whether the right entries are found, not how well the
leftovers fit.

True rank (3, 15) x guessed rank (1, 3, 15, 30) x outlier magnitude
(1.5, 2, 3, 6, 12 x max).

Result as of 23 Dec 2026.  Sensitivity is rank-proof: 100% of outliers flagged
in every cell but the guess-1 column rows (99%), so misspecifying the rank by a
factor of 15 either way does not cause misses.  Specificity has a threshold near
3-6 x max for SCATTERED corruption -- 0 false positives at 6x and 12x, 5-24 at
3x, 56-207 at 2x, 156-504 at 1.5x against 11,844 clean entries.  Structured
corruption shows no such threshold (at most 14 false positives at 1.5x), because
a constant column is systematically irreconcilable with the low-rank structure
of its neighbours while a scattered entry at 1.5 x max is within honest
variation.  So the two corruption types are easy and hard in the OPPOSITE order
from LTS, which is the strongest evidence that the polished target does
something residual-ranking cannot.

Rank only matters below the specificity threshold and only for scattered
corruption, where under-guessing roughly doubles false positives (504 against
268 at 1.5x, true rank 15).  Over-guessing stays mild throughout.
"""

import numpy as np

from pipeline import (contaminate, mask_from_weights, polished_weights, score,
                      synthetic)

REPS, SHAPE = 10, (200, 60)
MULTIPLES, TRUE_RANKS, GUESSES = (1.5, 2, 3, 6, 12), (3, 15), (1, 3, 15, 30)


def main():
    for kind in ("scattered", "columns"):
        print(f"\n=== {kind}: caught% / false positives, {SHAPE}, "
              f"{REPS} replicates ===")
        print(f"{'outlier':>8s} {'true':>5s}"
              + "".join(f"{'guess ' + str(g):>16s}" for g in GUESSES))
        for multiple in MULTIPLES:
            for true_rank in TRUE_RANKS:
                cells = []
                for guess in GUESSES:
                    caught, false = [], []
                    for rep in range(REPS):
                        X = synthetic(rep, SHAPE, true_rank)
                        Xc, bad, gone = contaminate(X, kind, 100 + rep,
                                                    multiple=multiple)
                        g = np.random.default_rng(1000 + rep)
                        B0 = [g.random((SHAPE[0], guess)) + .1,
                              g.random((SHAPE[1], guess)) + .1]
                        D, obs, _ = polished_weights(Xc, B0)
                        keep = mask_from_weights(D, obs, guess)
                        c, f = score(bad, gone, keep)
                        caught.append(c); false.append(f)
                    cells.append(f"{100*np.median(caught):3.0f}% /"
                                 f" {np.median(false):5.0f}")
                print(f"{str(multiple) + 'x':>8s} {true_rank:>5d}"
                      + "".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
