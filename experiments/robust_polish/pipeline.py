"""Outlier-resistant factorization: detect with a polished target, then refit
through a mask.

Three steps, all fast-HALS, no multiplicative solver anywhere:

  1. Fit with a polished target.  This is a DETECTOR, not an estimate -- its
     factors are discarded.  On column-corrupted data its own NRMSE is 8.39,
     worse than not fitting at all, while its residual ranking is perfect.
  2. Threshold the weights into a binary mask, with a per-line floor so no row
     or column is left underdetermined.
  3. Refit with the flagged entries marked NaN, from a FRESH random start.

Three choices here look like oversights and are not.  Each is recorded with the
measured cost of the alternative, because each will otherwise be "fixed" by
someone tidying up.

  * step 3 starts cold, discarding the factors step 1 just computed.  Reusing
    them is the single largest error available here: on column corruption,
    warm 0.0066 at 60% of replicates good, cold 0.0059 at 95%.  At round 1 the
    warm arm sits at 0.2862 against the cold arm's 0.0090 FROM THE SAME MASK.
  * the CIM scale stays mean(E^2), which is not robust -- the outliers inflate
    it.  That is the point: these residuals are heteroscedastic, so a tight
    robust scale reads honest spread as contamination.  A MAD scale drops 978
    of 2,960 clean entries on scattered corruption.
  * the guard floor is capped at half the line.  Uncapped, 2*rank exceeds the
    line length at high guessed rank, every line is permanently deficient, the
    guard restores everything and detection returns nothing.

Measured limits are in METHODS.md.  Everything here is synthetic; no real
dataset has been tried.

Run `python exp1_lts_vs_polish.py` etc. from this directory with the enainem
source importable (ENAINEM=/path/to/enainem, or installed).
"""

import os
import sys

import numpy as np

_SRC = os.environ.get("ENAINEM")
if _SRC:
    sys.path.insert(0, _SRC)

from enainem.core import _generate_tensor, EPSILON  # noqa: E402
from enainem._weighted import _fit_weighted_coordinate_descent  # noqa: E402

SOLVER = dict(update=[True, True], l1_reg=np.zeros(2), l2_reg=np.zeros(2),
              tol=1e-6, random_state=0, verbose=0)


# ----------------------------------------------------------------- detection

def polished_weights(X, B0, n_refresh=12, inner=40, scale="mean"):
    """Step 1.  Fit against a polished target; return the weights, not the fit.

    Tolerates NaN in X, which the packaged stage 1 does not.  Three changes
    make that work: nanmean for the global quantities, a target that stays NaN
    wherever X is NaN (nothing is invented for an unmeasured entry -- which was
    the stated reason polish refused missing data), and the masked solver
    inside instead of the plain one.
    """
    obs = ~np.isnan(X)
    avg = np.nanmean(X)
    X0 = np.nan_to_num(X)
    B = [b.copy() for b in B0]
    for _ in range(n_refresh):
        D, _ = _weights(X, B, obs, scale)
        target = np.where(obs, avg * (1 - D) + D * X0, np.nan)
        B = _fit_weighted_coordinate_descent(target, B, max_iter=inner, **SOLVER)[0]
    D, s = _weights(X, B, obs, scale)
    return D, obs, s


def _weights(X, B, obs, scale, fixed=None):
    R = np.where(obs, X - _generate_tensor(B), np.nan)
    R2 = np.square(np.nan_to_num(R))
    if fixed is not None:
        s = fixed
    elif scale == "mean":
        s = np.nanmean(np.square(R))
    else:                                    # MAD; worse everywhere, kept for study
        s = 2.0 * (1.4826 * np.nanmedian(np.abs(R))) ** 2
    return np.exp(-R2 / max(s, EPSILON)), s


def mask_from_weights(D, obs, rank, tau=0.5, min_weight=1e-3, floor_on="observed"):
    """Step 2.  Threshold, then restore deficient lines.

    A line below its floor gets its best-weighted entries back, but only those
    still carrying some credibility (min_weight), so a line that is corrupt
    throughout stays empty instead of having outliers pushed into it.

    One pass over rows then columns is provably enough: restoration only ever
    adds entries, so fixing columns cannot push a row back below its floor.
    """
    keep = (D >= tau) & obs
    for axis in (1, 0):
        counts = keep.sum(axis=axis)
        available = obs.sum(axis=axis)
        length = keep.shape[1] if axis == 1 else keep.shape[0]
        for k in range(len(counts)):
            base = available[k] if floor_on == "observed" else length
            floor = min(2 * rank, base // 2)
            line_keep = keep[k, :] if axis == 1 else keep[:, k]
            if line_keep.sum() >= floor:
                continue
            line_D = D[k, :] if axis == 1 else D[:, k]
            line_obs = obs[k, :] if axis == 1 else obs[:, k]
            for idx in np.argsort(-line_D):
                if line_keep.sum() >= floor or line_D[idx] < min_weight:
                    break
                if line_obs[idx]:
                    line_keep[idx] = True
            if axis == 1:
                keep[k, :] = line_keep
            else:
                keep[:, k] = line_keep
    return keep


# ------------------------------------------------------------------ pipeline

def fit_robust(X, rank, seed=0, tau=0.5, max_rounds=3, scale="mean",
               floor_on="observed", cold=True):
    """All three steps.  Returns (factors, mask, rounds_used).

    `mask` is True where an entry was used.  Rounds stop as soon as the mask
    repeats, which on every synthetic case tried so far happens immediately --
    so the loop costs one extra weight computation, not a second refit.  Keep
    it anyway: iteration only ever mattered when round-1 detection was wrong,
    and mild corruption has not been tested here.
    """
    rng = np.random.default_rng(seed)
    shape = X.shape

    def start(k):
        return [rng.random((shape[0], k)) + .1, rng.random((shape[1], k)) + .1]

    D, obs, scale_value = polished_weights(X, start(rank), scale=scale)
    fit, previous, rounds = None, None, 0
    for rounds in range(1, max_rounds + 1):
        if rounds > 1:
            D, _ = _weights(X, fit, obs, scale, fixed=scale_value)
        keep = mask_from_weights(D, obs, rank, tau, floor_on=floor_on)
        if previous is not None and np.array_equal(keep, previous):
            break
        previous = keep
        init = start(rank) if (rounds == 1 and cold) else [b.copy() for b in fit]
        fit = _fit_weighted_coordinate_descent(np.where(keep, X, np.nan), init,
                                              max_iter=600, **SOLVER)[0]
    return fit, keep, rounds


# ------------------------------------------------- shared experiment helpers

def synthetic(seed, shape=(120, 25), rank=3, structure="dense", noise=0.02):
    rng = np.random.default_rng(seed)
    F = [rng.exponential(size=(d, rank)) for d in shape]
    if structure == "sparse":
        for i, f in enumerate(F):
            live = rng.random(f.shape) < 0.35
            live[np.arange(f.shape[0]), rng.integers(0, rank, f.shape[0])] = True
            F[i] = f * live
    elif structure == "collinear":
        for i, f in enumerate(F):
            F[i] = rng.exponential(size=(f.shape[0], 1)) + 0.08 * f
    X = F[0] @ F[1].T
    return np.maximum(X + noise * X.mean() * rng.random(X.shape), 0)


def contaminate(X, kind, seed, multiple=12, fraction=0.013, missing=0.0):
    """Returns (corrupted, outlier_mask, missing_mask).  The two masks are
    disjoint: an entry is corrupted or unmeasured, never both."""
    rng = np.random.default_rng(seed)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        n = max(4, int(round(fraction * X.size)))
        bad.ravel()[rng.choice(X.size, n, replace=False)] = True
    elif kind == "columns":
        cols = rng.choice(X.shape[1], max(1, X.shape[1] // 8), replace=False)
        bad[:, cols] = True
    else:
        raise ValueError(kind)
    out = X.copy()
    out[bad] = X.max() * multiple
    gone = np.zeros(X.size, bool)
    if missing:
        pool = np.flatnonzero(~bad.ravel())
        gone[rng.choice(pool, int(round(missing * X.size)), replace=False)] = True
    gone = gone.reshape(X.shape)
    out[gone] = np.nan
    return out, bad, gone


def nrmse(truth, fitted, where):
    return (np.sqrt(((truth[where] - fitted[where]) ** 2).mean())
            / truth[where].std())


def score(bad, gone, keep):
    """(share of outliers flagged, count of clean observed entries flagged)."""
    flagged = (~keep) & (~gone)
    return (flagged & bad).sum() / max(bad.sum(), 1), int((flagged & ~bad).sum())
