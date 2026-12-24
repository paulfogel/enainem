"""Does the pipeline hold outside the friendly generator?

Eight settings: shape from 500x15 to 40x200, rank 3 and 8, sparse factors
(block structure, the most realistic of the eight), near-collinear components,
and 30% noise.  Both corruption types.

Result as of 23 Dec 2026: 100% of outliers flagged and zero false positives in
all sixteen configurations, mask stable after one refit in all sixteen, and the
pipeline ahead of polish in fifteen.  The exception is scattered corruption at
30% noise, where detection is still perfect -- so the mask equals the oracle's
and 0.089 is simply the noise floor, not a failure.
"""

import numpy as np

from pipeline import (SOLVER, contaminate, fit_robust, nrmse, score, synthetic)
from enainem.core import _fit_coordinate_descent
from enainem._polish import _fit_polished_coordinate_descent

REPS = 20
SETTINGS = [
    ("base 120x25 r3", (120, 25), 3, "dense", 0.02),
    ("square 60x60 r3", (60, 60), 3, "dense", 0.02),
    ("tall 500x15 r3", (500, 15), 3, "dense", 0.02),
    ("wide 40x200 r3", (40, 200), 3, "dense", 0.02),
    ("rank 8 120x25", (120, 25), 8, "dense", 0.02),
    ("sparse factors", (120, 25), 3, "sparse", 0.02),
    ("collinear comps", (120, 25), 3, "collinear", 0.02),
    ("noise 30%", (120, 25), 3, "dense", 0.30),
]


def main():
    for kind in ("scattered", "columns"):
        print(f"\n=== {kind} ===")
        print(f"{'setting':20s} {'plain':>8s} {'polish':>8s} {'pipeline':>9s} "
              f"{'caught':>7s} {'false':>6s} {'rounds':>7s}")
        for name, shape, rank, structure, noise in SETTINGS:
            plain, polish, pipe, caught, false, rounds = [], [], [], [], [], []
            for rep in range(REPS):
                X = synthetic(rep, shape, rank, structure, noise)
                Xc, bad, gone = contaminate(X, kind, 100 + rep)
                ok = ~bad
                g = np.random.default_rng(1000 + rep)
                B0 = [g.random((shape[0], rank)) + .1,
                      g.random((shape[1], rank)) + .1]

                B = _fit_coordinate_descent(Xc, [b.copy() for b in B0],
                                            max_iter=600, **SOLVER)[0]
                plain.append(nrmse(X, B[0] @ B[1].T, ok))
                B = _fit_polished_coordinate_descent(
                    Xc, [b.copy() for b in B0], max_iter=600,
                    target_polish="CIM", **SOLVER)[0]
                polish.append(nrmse(X, B[0] @ B[1].T, ok))

                fit, keep, used = fit_robust(Xc, rank, seed=5000 + rep)
                pipe.append(nrmse(X, fit[0] @ fit[1].T, ok))
                c, f = score(bad, gone, keep)
                caught.append(c); false.append(f); rounds.append(used)
            print(f"{name:20s} {np.median(plain):8.4f} {np.median(polish):8.4f} "
                  f"{np.median(pipe):9.4f} {100*np.median(caught):6.0f}% "
                  f"{np.median(false):6.0f} {np.median(rounds):7.1f}")
        print("  caught = share of outliers flagged; false = clean entries flagged")


if __name__ == "__main__":
    main()
