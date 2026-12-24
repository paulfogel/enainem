"""Does a binary-weight LTS-style fast-HALS beat CIM Target Polish?

Answer: no on its own.  LTS is bimodal on scattered corruption and blind to
structured corruption, because a constant block is rank-1 and the model
absorbs it -- median squared residual 1.015e-4 on corrupted entries against
2.715e-1 on clean ones, so the outliers are the BEST-fit entries in the matrix
and ranking residuals cannot see them.

The pipeline (detect with a polished target, mask, cold refit) reaches the
accuracy the masked solver gets when it is handed the true outlier set.
"""

import numpy as np

from pipeline import (SOLVER, contaminate, fit_robust, nrmse, score, synthetic)
from enainem.core import _fit_coordinate_descent
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent

REPS, SHAPE, RANK = 20, (120, 25), 3


def lts(X, B0, trim, n_cstep=80, inner=5):
    """Fixed target, moving trim: alternate masked fast-HALS with a C-step.

    Trimming starts from iteration 1 deliberately.  Letting the fit converge
    first poisons the C-step: the model has already absorbed the outliers, so
    the residual ranks them as the best-fitting entries.
    """
    B = [b.copy() for b in B0]
    keep = np.ones(X.shape, bool)
    h = int(round((1 - trim) * X.size))
    for _ in range(n_cstep):
        B = _fit_weighted_coordinate_descent(np.where(keep, X, np.nan), B,
                                            max_iter=inner, **SOLVER)[0]
        R2 = (X - B[0] @ B[1].T) ** 2
        new = np.zeros(X.size, bool)
        new[np.argpartition(R2.ravel(), h - 1)[:h]] = True
        keep = new.reshape(X.shape)
    return B, ~keep


def main():
    for kind in ("scattered", "columns"):
        rows = {}
        for rep in range(REPS):
            X = synthetic(rep, SHAPE, RANK)
            Xc, bad, gone = contaminate(X, kind, 100 + rep)
            ok = ~bad
            g = np.random.default_rng(1000 + rep)
            B0 = [g.random((SHAPE[0], RANK)) + .1, g.random((SHAPE[1], RANK)) + .1]

            B = _fit_coordinate_descent(Xc, [b.copy() for b in B0],
                                        max_iter=600, **SOLVER)[0]
            rows.setdefault("plain", []).append(nrmse(X, B[0] @ B[1].T, ok))

            for loss in ("CIM", "Huber", "L21"):
                B = _fit_polished_coordinate_descent(
                    Xc, [b.copy() for b in B0], max_iter=600,
                    target_polish=loss, **SOLVER)[0]
                rows.setdefault("polish " + loss, []).append(
                    nrmse(X, B[0] @ B[1].T, ok))

            for trim in (0.02, 0.05, 0.10, 0.15):
                B, _ = lts(Xc, B0, trim)
                rows.setdefault(f"LTS {int(trim*100)}%", []).append(
                    nrmse(X, B[0] @ B[1].T, ok))

            B = _fit_weighted_coordinate_descent(
                np.where(bad, np.nan, Xc), [b.copy() for b in B0],
                max_iter=600, **SOLVER)[0]
            rows.setdefault("oracle mask", []).append(nrmse(X, B[0] @ B[1].T, ok))

            fit, keep, _ = fit_robust(Xc, RANK, seed=5000 + rep)
            rows.setdefault("pipeline", []).append(nrmse(X, fit[0] @ fit[1].T, ok))
            caught, false = score(bad, gone, keep)
            rows.setdefault("_detect", []).append((caught, false))

        base = np.median(rows["plain"])
        print(f"\n=== {kind}: {bad.sum()} of {X.size} entries corrupted, "
              f"{REPS} replicates ===")
        print(f"{'method':14s} {'median NRMSE':>13s} {'IQR':>20s} {'ratio':>8s}")
        for name, values in rows.items():
            if name.startswith("_"):
                continue
            v = np.array(values)
            iqr = f"[{np.percentile(v, 25):.4f}, {np.percentile(v, 75):.4f}]"
            tail = "--" if name == "plain" else f"{base/np.median(v):7.1f}x"
            print(f"{name:14s} {np.median(v):13.4f} {iqr:>20s} {tail}")
        det = rows["_detect"]
        print(f"  pipeline detection: {100*np.median([d[0] for d in det]):.0f}%"
              f" of outliers flagged, {np.median([d[1] for d in det]):.0f}"
              f" clean entries flagged")


if __name__ == "__main__":
    main()
