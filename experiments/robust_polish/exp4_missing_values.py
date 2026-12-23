"""Does detection survive genuinely missing data?

The packaged polish solver refuses missing values, on the grounds that
"polishing pulls the target toward a mean that has no meaning for an entry that
was never measured".  That is true of the target, and it is a reason to leave
those entries alone rather than a reason to refuse the data: the polished target
simply keeps NaN where X is NaN, and the masked solver -- which is now the
second step anyway -- handles the rest natively.

Result as of 23 Dec 2026.  Scattered corruption is unaffected to 40% missing:
100% of outliers flagged, zero false positives.  Structured corruption is
perfect to 15% missing and then loses sensitivity -- 97% at 30%/rank 3, 85% at
30%/rank 15, 73% at 40%/rank 15.  False positives stay at zero throughout, so
the failure is missed outliers, which is the safer direction and the harder one
to notice.

The guard was NOT the cause, contrary to the first hypothesis: basing its floor
on the observed count rather than the line length gives identical results at
30% and recovers only the worst cell at 40% (73% -> 85%).  The detector itself
loses grip.  Likely because a constant column with 40% of its values missing has
fewer constraints to violate, so the factorization can accommodate it -- which
is why rank 15 is consistently worse than rank 3.  Untested.

PMC sits near 15% missing, i.e. inside the safe region.
"""

import numpy as np

from pipeline import (contaminate, mask_from_weights, polished_weights, score,
                      synthetic)

REPS, SHAPE = 10, (200, 60)


def main():
    for kind in ("scattered", "columns"):
        print(f"\n=== {kind}: detection with genuine missing data, {SHAPE} ===")
        print(f"{'missing':>8s} {'true r':>7s}"
              f"{'floor=length':>22s}{'floor=observed':>22s}")
        for missing in (0.0, 0.05, 0.15, 0.30, 0.40):
            for rank in (3, 15):
                cells = []
                for floor_on in ("length", "observed"):
                    caught, false = [], []
                    for rep in range(REPS):
                        X = synthetic(rep, SHAPE, rank)
                        Xc, bad, gone = contaminate(X, kind, 100 + rep,
                                                    missing=missing)
                        g = np.random.default_rng(1000 + rep)
                        B0 = [g.random((SHAPE[0], rank)) + .1,
                              g.random((SHAPE[1], rank)) + .1]
                        D, obs, _ = polished_weights(Xc, B0)
                        keep = mask_from_weights(D, obs, rank, floor_on=floor_on)
                        c, f = score(bad, gone, keep)
                        caught.append(c); false.append(f)
                    cells.append(f"{100*np.median(caught):3.0f}% /"
                                 f" {np.median(false):5.0f}")
                print(f"{100*missing:7.0f}% {rank:7d}"
                      + "".join(f"{c:>22s}" for c in cells))
        print("  caught / false among OBSERVED entries only")


if __name__ == "__main__":
    main()
