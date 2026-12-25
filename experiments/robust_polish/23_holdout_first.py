"""Hold out first, then fit, then judge on the held-out entries.

  1. hide 10% of all entries at random, before any detection
  2. run the whole robust fit (detector, mask, refit) on the other 90%
  3. judge it on the hidden entries
  4. if accepted, flag the hidden entries with the detector's own weights and
     refit on everything, warm, from the accepted factors

The hidden entries contain outliers in the same proportion as the rest, so
they are flagged by the detector's rule before the fit is scored on them: a
hidden entry is flagged when its weight is below the threshold used, or when
it lies in a fiber whose training entries were all masked.
Three scores are recorded:

  error     relative error on the hidden entries that are not flagged
  ratio     that error over the same error on the kept training entries
  flagged   share of hidden entries flagged over share of training entries
            masked (about 1 when the detector generalizes)

Three-way design of 20_three_way.py: 40 x 25 x 12, 16 cells, 10 replicates.
A fit is "good" when the NRMSE of the FINAL fit on honest entries is below 0.1.

Run:  python 23_holdout_first.py /path/to/repo [replicates] [first replicate]
"""
from _harness import *
from enainem._common import _generate_tensor
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent

DIMS, HOLD = (40, 25, 12), 0.10
Z = np.zeros(3)


def rel(X, R, where):
    return float(np.linalg.norm((X - R)[where]) / max(np.linalg.norm(X[where]), 1e-300))


rows = []
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
FIRST = int(sys.argv[3]) if len(sys.argv) > 3 else 0     # first replicate
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in (3, 15):
            for rep in range(FIRST, FIRST + NREP):
                X = generate(rep, rank, sparse, DIMS)
                Xc, bad = corrupt(X, rep, kind)
                seed = 20_000 + rep
                hidden = np.random.default_rng(777 + rep).random(Xc.shape) < HOLD
                train = np.where(hidden, np.nan, Xc)
                info = {}
                try:
                    B, _, _, _, keep, D, B1 = _fit_polished_coordinate_descent(
                        train, [np.ones((n, rank)) for n in DIMS], [True] * 3, Z, Z,
                        1e-6, 200, seed, 0, return_weights=True, info=info)
                except DivergedFitError:
                    rows.append((sparse, kind, rank, rep, np.nan, np.nan, np.nan, np.nan, np.nan, True))
                    continue
                # the detector's own weights on the hidden entries
                r1 = Xc - _generate_tensor(B1)
                live = ~hidden & (Xc != 0)
                scale = max(float(np.mean(r1[live] ** 2)), 1e-300)
                flag_hidden = hidden & (np.exp(-r1 ** 2 / scale) < info["tau"])
                # a hidden entry of a fiber whose training entries were all
                # masked belongs to a line the detector condemned whole
                for dim in range(3):
                    dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(~hidden, dim, -1).any(-1)
                    np.moveaxis(flag_hidden, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
                R = _generate_tensor(B)
                clean_hidden = hidden & ~flag_hidden
                err_hidden = rel(Xc, R, clean_hidden)
                err_kept = rel(Xc, R, keep)
                masked_share = (~keep & ~hidden).sum() / (~hidden).sum()
                flag_share = flag_hidden.sum() / hidden.sum()
                # extension: everything but the flagged, warm from the fit
                full_keep = keep | clean_hidden
                final = _fit_weighted_coordinate_descent(
                    np.where(full_keep, Xc, np.nan), [b.copy() for b in B],
                    [True] * 3, Z, Z, 1e-4, 200, seed, 0)[0]
                rows.append((sparse, kind, rank, rep, nrmse(X, R, ~bad), nrmse(X, _generate_tensor(final), ~bad),
                             err_hidden, err_hidden / max(err_kept, 1e-12),
                             (flag_share + 1e-4) / (masked_share + 1e-4), False))

print(f"replicates {FIRST} to {FIRST + NREP - 1}")
refused = sum(r[9] for r in rows)
A = np.array([r[4:9] for r in rows if not r[9]])
meta = [r for r in rows if not r[9]]
good, poor = A[:, 1] < 0.1, A[:, 1] >= 0.1
print(f"fits {len(rows)}: refused as run-away {refused}; final fit good {good.sum()}, poor {poor.sum()}")
print(f"fit on 90%: good {int((A[:, 0] < 0.1).sum())}, poor {int((A[:, 0] >= 0.1).sum())}\n")
print("the poor final fits      NRMSE 90%  NRMSE final  hidden error  ratio to kept  flagged ratio")
for r, a in zip(meta, A):
    if a[1] >= 0.1:
        print(f"  {'sparse' if r[0] else 'dense':6s} {r[1]:9s} r{r[2]:<2d} rep {r[3]}  {a[0]:8.3f}  {a[1]:10.3f}  {a[2]:11.3f}  {a[3]:12.2f}  {a[4]:12.2f}")
names = ("hidden error", "ratio to kept error", "flagged ratio")
print()
for j, name in enumerate(names, start=2):
    g, p = A[good, j], A[poor, j]
    print(f"{name:20s} good: min {g.min():.3g} median {np.median(g):.3g} max {g.max():.3g} | poor: min {p.min():.3g} median {np.median(p):.3g} max {p.max():.3g}")
print("\nAs a gate (refuse above a cut):")
for j, name in enumerate(names, start=2):
    g, p = A[good, j], A[poor, j]
    print(f"  {name:20s} poor refused with no good fit refused: {int((p > g.max()).sum()):2d} of {len(p)};  good refused to refuse every poor one: {int((g >= p.min()).sum()):3d} of {len(g)}")
for cut in (0.05, 0.10, 0.20, 0.30):
    print(f"  hidden error above {cut:.2f}: refuses {int((A[poor, 2] > cut).sum()):2d} of {poor.sum()} poor and {int((A[good, 2] > cut).sum()):3d} of {good.sum()} good")
for cut in (1.5, 2.0, 3.0, 5.0):
    print(f"  ratio to kept above {cut:.1f}: refuses {int((A[poor, 3] > cut).sum()):2d} of {poor.sum()} poor and {int((A[good, 3] > cut).sum()):3d} of {good.sum()} good")

print("\nWhere the gate at 0.05 refuses a good fit:")
for sp in (False, True):
    for kd in ("none", "scattered", "fiber", "slice"):
        sel = np.array([(r[0] == sp and r[1] == kd) for r in meta])
        print(f"  {'sparse' if sp else 'dense':6s} {kd:9s} good refused {int(((A[:, 2] > 0.05) & good & sel).sum()):2d} of {int((good & sel).sum()):2d};  poor refused {int(((A[:, 2] > 0.05) & poor & sel).sum())} of {int((poor & sel).sum())}")
