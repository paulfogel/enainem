"""Where the error sits in two poor tensor fits that pass the held-out check.

Sparse tensors of rank 15 with NO outlier planted (design of 26, replicates
11 and 12). The robust fit on 90% is split over four groups of entries:

  kept      training entries the detector kept
  masked    training entries the detector masked (all honest here)
  scored    hidden entries the check scores
  flagged   hidden entries the detector's rule flags, left out of the score

The check sees "scored" only. For comparison, replicate 11 on its first
draw, where the fit is good.

Run:  python 29_blind_spot.py /path/to/repo
"""
from _harness import *
from enainem._common import _generate_tensor
from enainem._polish import _fit_polished_coordinate_descent

DIMS, RANK, Z = (40, 25, 12), 15, np.zeros(3)


def rel(X, R, where):
    return float(np.linalg.norm((X - R)[where]) / max(np.linalg.norm(X[where]), 1e-300)) if where.any() else np.nan


print("replicate, draw | masked of training | scored, flagged | relative error: kept  masked  scored  flagged  all hidden"
      " | share of squared error on masked | NRMSE")
for rep, draw in ((11, 2), (12, 0), (11, 0)):
    X = generate(rep, RANK, True, DIMS)
    hidden = np.random.default_rng(777 + rep + 1000 * draw).random(X.shape) < 0.10
    train, info = ~hidden, {}
    B, _, _, _, keep, _, B1 = _fit_polished_coordinate_descent(
        np.where(hidden, np.nan, X), [np.ones((n, RANK)) for n in DIMS], [True] * 3, Z, Z, 1e-6, 200,
        20_000 + rep, 0, return_weights=True, info=info)
    r1 = X - _generate_tensor(B1)
    live = train & (X != 0)
    scale = max(float(np.mean(r1[live] ** 2)), 1e-300)
    flag = hidden & (np.exp(-r1 ** 2 / scale) < info["tau"])
    for dim in range(3):
        dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(train, dim, -1).any(-1)
        np.moveaxis(flag, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
    R = _generate_tensor(B)
    scored, masked = hidden & ~flag, train & ~keep
    sq = (X - R) ** 2
    print(f"  {rep}, {draw + 1}          | {int(masked.sum()):4d} of {int(train.sum())} ({100 * masked.sum() / train.sum():.1f}%) |"
          f" {int(scored.sum())}, {int(flag.sum()):3d}    | {rel(X, R, train & keep):20.3f} {rel(X, R, masked):7.3f} {rel(X, R, scored):7.3f}"
          f" {rel(X, R, flag):8.3f} {rel(X, R, hidden):11.3f} | {sq[masked].sum() / sq.sum():31.2f} | {nrmse(X, R, np.ones(X.shape, bool)):.3f}")
