"""Can a poor three-way fit be identified without knowing the truth?

Two checks that judge a fit on something it was not fitted to, on the 160
fits of 20_three_way.py (40 x 25 x 12, 16 cells, 10 replicates):

  holdout   hide 10% of the kept entries at random, refit, and measure the
            relative error on the hidden entries
  restarts  refit the same masked data from 3 random starts and match the
            components with the first fit (factor match score, 1 = identical)

A fit is "good" when its NRMSE on the honest entries is below 0.1.

Run:  python 22_three_way_verifiers.py /path/to/repo [replicates]
"""
from _harness import *
from scipy.optimize import linear_sum_assignment
from enainem._init import _initialize_ntf
from enainem._polish import _fit_polished_coordinate_descent, _peak, _runaway
from enainem._weighted import _fit_weighted_coordinate_descent

DIMS, HOLD, N_START = (40, 25, 12), 0.10, 3
Z = np.zeros(3)


def refit(masked, rank, start, seed):
    if start == "nndsvd":
        B0 = _initialize_ntf(masked, rank, None, "nndsvd", False, seed)
    else:
        rng = np.random.default_rng(seed)
        B0 = [rng.random((n, rank)) + 0.1 for n in masked.shape]
    return _fit_weighted_coordinate_descent(masked, B0, [True] * 3, Z, Z, 1e-4, 200, seed, 0)[0]


def match_score(A, B):
    """Mean over matched components of the product over modes of the cosines."""
    k = A[0].shape[1]
    S = np.ones((k, k))
    for a, b in zip(A, B):
        a = a / np.maximum(np.linalg.norm(a, axis=0), 1e-300)
        b = b / np.maximum(np.linalg.norm(b, axis=0), 1e-300)
        S *= a.T @ b
    r, c = linear_sum_assignment(-S)
    return float(S[r, c].mean())


rows = []
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in (3, 15):
            for rep in range(NREP):
                X = generate(rep, rank, sparse, DIMS)
                Xc, bad = corrupt(X, rep, kind)
                seed = 20_000 + rep
                try:
                    out = _fit_polished_coordinate_descent(
                        Xc, [np.ones((n, rank)) for n in DIMS], [True] * 3, Z, Z,
                        1e-6, 200, seed, 0, return_mask=True)
                except DivergedFitError:
                    continue
                B, keep = out[0], out[4]
                err = nrmse(X, recon(B), ~bad)
                x_max = float(Xc[keep].max())
                # holdout
                rng = np.random.default_rng(777 + rep)
                hidden = keep & (rng.random(Xc.shape) < HOLD)
                Bh = refit(np.where(keep & ~hidden, Xc, np.nan), rank, "nndsvd", seed)
                Rh = recon(Bh)
                hold = float(np.linalg.norm((Xc - Rh)[hidden]) / np.linalg.norm(Xc[hidden]))
                seen = keep & ~hidden
                insample = float(np.linalg.norm((Xc - Rh)[seen]) / np.linalg.norm(Xc[seen]))
                # restarts
                masked = np.where(keep, Xc, np.nan)
                scores = []
                for s in range(N_START):
                    Br = refit(masked, rank, "random", 5000 + 10 * rep + s)
                    scores.append(0.0 if _runaway(_peak(Br), x_max) else match_score(B, Br))
                rows.append((sparse, kind, rank, rep, err, hold, hold / max(insample, 1e-12), min(scores)))

A = np.array([r[4:] for r in rows])
good, poor = A[:, 0] < 0.1, A[:, 0] >= 0.1
print(f"fits {len(A)}: good {good.sum()}, poor {poor.sum()}\n")
print("the poor fits            NRMSE   holdout  holdout/in-sample  min match score")
for r in rows:
    if r[4] >= 0.1:
        print(f"  {'sparse' if r[0] else 'dense':6s} {r[1]:9s} r{r[2]:<2d} rep {r[3]}  {r[4]:6.3f}  {r[5]:7.3f}  {r[6]:12.2f}  {r[7]:12.3f}")
names = ("holdout relative error", "holdout / in-sample", "min match score over 3 restarts")
print()
for j, name in enumerate(names, start=1):
    g, p = A[good, j], A[poor, j]
    print(f"{name:32s} good: min {g.min():.3g} median {np.median(g):.3g} max {g.max():.3g} | poor: min {p.min():.3g} median {np.median(p):.3g} max {p.max():.3g}")
print("\nAs a verifier (refuse when the statistic is on the wrong side of a cut):")
for j, name, high_is_bad in ((1, names[0], True), (2, names[1], True), (3, names[2], False)):
    g, p = A[good, j], A[poor, j]
    if high_is_bad:
        strict = int((p > g.max()).sum()); lax = int((g >= p.min()).sum())
    else:
        strict = int((p < g.min()).sum()); lax = int((g <= p.max()).sum())
    print(f"  {name:32s} poor fits caught with no good fit refused: {strict:2d} of {len(p)};  good fits refused to catch every poor one: {lax:3d} of {len(g)}")
for cut in (0.99, 0.95, 0.90, 0.80):
    print(f"  match score below {cut:.2f}: refuses {int((A[poor, 3] < cut).sum()):2d} of {poor.sum()} poor and {int((A[good, 3] < cut).sum()):3d} of {good.sum()} good")
print("\nMatch score by fitted rank (rank 15 exceeds the third mode's 12 levels):")
R = np.array([r[2] for r in rows])
for rank in (3, 15):
    g, p = A[good & (R == rank), 3], A[poor & (R == rank), 3]
    print(f"  rank {rank:2d}: good n={len(g)} min {g.min():.3f} median {np.median(g):.3f} | poor n={len(p)} min {p.min():.3f} max {p.max():.3f}"
          f" | below 0.90: {int((p < 0.9).sum())} of {len(p)} poor, {int((g < 0.9).sum())} of {len(g)} good")
    for kind_sparse in (False, True):
        sel = good & (R == rank) & (np.array([r[0] for r in rows]) == kind_sparse)
        print(f"           {'sparse' if kind_sparse else 'dense '} good fits below 0.90: {int((A[sel, 3] < 0.9).sum())} of {int(sel.sum())}")
