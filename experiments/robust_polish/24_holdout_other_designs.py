"""The hold-out-first gate of 23_holdout_first.py on designs it was not set on.

The cut is frozen at 0.05. Two designs, chosen before running:

  A  same generator, other shape and ranks: 60 x 30 x 20, ranks 3 and 10
  B  other generator: 25 x 40 x 15, ranks 4 and 8, gamma(2) factors, half of
     the factor entries zeroed in the sparse case, 5% noise, outliers at 5
     times the clean maximum

Corruption scales with the shape: scattered 1.3% of entries, fibers on 12% of
the (i, j) pairs, one slice.

Run:  python 24_holdout_other_designs.py /path/to/repo A|B [replicates]
"""
from _harness import *
from enainem._common import _generate_tensor
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent

DESIGNS = {
    "A": dict(dims=(60, 30, 20), ranks=(3, 10), dist="exponential", zero_frac=0.70, noise=0.02, mag=12.0),
    "B": dict(dims=(25, 40, 15), ranks=(4, 8), dist="gamma", zero_frac=0.50, noise=0.05, mag=5.0),
}
CUT, HOLD = 0.05, 0.10
Z = np.zeros(3)
which = sys.argv[2] if len(sys.argv) > 2 else "A"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
P = DESIGNS[which]


def make(rep, rank, sparse):
    rng = np.random.default_rng(rep)
    factors = []
    for dim in P["dims"]:
        A = rng.exponential(size=(dim, rank)) if P["dist"] == "exponential" else rng.gamma(2.0, size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < P["zero_frac"]] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = np.einsum("ir,jr,kr->ijk", *factors)
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + P["noise"] * X[support].mean() * rng.random(X.shape) * support, 0.0)


def spoil(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, int(round(0.013 * X.size)), replace=False)] = True
    elif kind == "fiber":
        n_pairs = X.shape[0] * X.shape[1]
        ii, jj = np.unravel_index(rng.choice(n_pairs, int(round(0.12 * n_pairs)), replace=False), X.shape[:2])
        bad[ii, jj, :] = True
    elif kind == "slice":
        bad[:, :, rng.integers(X.shape[2])] = True
    Xc = X.copy()
    Xc[bad] = X.max() * P["mag"]
    return Xc, bad


def rel(X, R, where):
    return float(np.linalg.norm((X - R)[where]) / max(np.linalg.norm(X[where]), 1e-300))


rows, runaway = [], 0
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in P["ranks"]:
            for rep in range(NREP):
                X = make(rep, rank, sparse)
                Xc, bad = spoil(X, rep, kind)
                seed = 20_000 + rep
                hidden = np.random.default_rng(777 + rep).random(Xc.shape) < HOLD
                info = {}
                try:
                    B, _, _, _, keep, D, B1 = _fit_polished_coordinate_descent(
                        np.where(hidden, np.nan, Xc), [np.ones((n, rank)) for n in P["dims"]],
                        [True] * 3, Z, Z, 1e-6, 200, seed, 0, return_weights=True, info=info)
                except DivergedFitError:
                    runaway += 1
                    continue
                r1 = Xc - _generate_tensor(B1)
                live = ~hidden & (Xc != 0)
                scale = max(float(np.mean(r1[live] ** 2)), 1e-300)
                flag_hidden = hidden & (np.exp(-r1 ** 2 / scale) < info["tau"])
                for dim in range(3):
                    dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(~hidden, dim, -1).any(-1)
                    np.moveaxis(flag_hidden, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
                clean_hidden = hidden & ~flag_hidden
                err_hidden = rel(Xc, _generate_tensor(B), clean_hidden)
                final = _fit_weighted_coordinate_descent(
                    np.where(keep | clean_hidden, Xc, np.nan), [b.copy() for b in B],
                    [True] * 3, Z, Z, 1e-4, 200, seed, 0)[0]
                caught = (~keep & bad & ~hidden).sum() / max((bad & ~hidden).sum(), 1)
                rows.append((sparse, kind, rank, rep, nrmse(X, _generate_tensor(final), ~bad), err_hidden, caught))

E = np.array([r[4] for r in rows]); H = np.array([r[5] for r in rows])
good, poor, refuse = E < 0.1, E >= 0.1, H > CUT
print(f"design {which}: {P}")
print(f"fits {len(rows) + runaway}: refused as run-away {runaway}; final fit good {good.sum()}, poor {poor.sum()}")
print(f"gate at {CUT}: accepted {int((~refuse).sum())}, of which good {int((~refuse & good).sum())} and poor {int((~refuse & poor).sum())};"
      f" refused {int(refuse.sum())}, of which poor {int((refuse & poor).sum())} and good {int((refuse & good).sum())}")
print(f"hidden error  good: median {np.median(H[good]):.3g} max {H[good].max():.3g}" + (f" | poor: min {H[poor].min():.3g} median {np.median(H[poor]):.3g}" if poor.any() else ""))
print("\ncell                 fits  good  poor | accepted: good poor | refused: good poor | min caught")
for sp in (False, True):
    for kd in ("none", "scattered", "fiber", "slice"):
        for rank in P["ranks"]:
            s = np.array([(r[0] == sp and r[1] == kd and r[2] == rank) for r in rows])
            c = [r[6] for r, k in zip(rows, s) if k]
            print(f"{'sparse' if sp else 'dense ':6s} {kd:9s} r{rank:<2d} {int(s.sum()):5d} {int((s & good).sum()):5d} {int((s & poor).sum()):5d} |"
                  f" {int((s & ~refuse & good).sum()):13d} {int((s & ~refuse & poor).sum()):4d} | {int((s & refuse & good).sum()):12d} {int((s & refuse & poor).sum()):4d} |"
                  + (f" {100 * min(c):5.0f}%" if kd != "none" and c else "     -"))
print("\npoor fits accepted:")
for r, e, h in zip(rows, E, H):
    if e >= 0.1 and h <= CUT:
        print(f"  {'sparse' if r[0] else 'dense'} {r[1]} r{r[2]} rep {r[3]}: final NRMSE {e:.3f}, hidden error {h:.4f}")
