"""A cold robust fit on the whole tensor against hold-out with warm extension.

Same tensors, same seed, design of 23_holdout_first.py (40 x 25 x 12):

  cold   robust fit on every entry: detector, mask, cold masked refit
  warm   as shipped: hide 10%, robust fit on the rest, warm refit on all
         entries (the fit is recorded whatever the check says)

"good" is an NRMSE below 0.1 on honest entries. Agreement is the relative
difference between the two reconstructions on the entries both kept.

Run:  python 27_cold_full_vs_warm.py /path/to/repo [replicates]
"""
from collections import Counter
from _harness import *
from enainem._common import _generate_tensor
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent

DIMS, Z = (40, 25, 12), np.zeros(3)
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rows = []
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in (3, 15):
            for rep in range(NREP):
                X = generate(rep, rank, sparse, DIMS)
                Xc, bad = corrupt(X, rep, kind)
                seed = 20_000 + rep
                start = lambda: [np.ones((n, rank)) for n in DIMS]
                row = dict(sparse=sparse, kind=kind, cold=None, warm=None)
                rows.append(row)
                Rc = None
                try:
                    out = _fit_polished_coordinate_descent(Xc, start(), [True] * 3, Z, Z, 1e-6, 200, seed, 0,
                                                           return_weights=True, info={})
                    Rc, keep_c = _generate_tensor(out[0]), out[4]
                    row.update(cold=nrmse(X, Rc, ~bad), cold_false=int((~keep_c & ~bad).sum()), cold_missed=int((keep_c & bad).sum()))
                except DivergedFitError:
                    pass
                hidden = np.random.default_rng(777 + rep).random(Xc.shape) < 0.10
                info = {}
                try:
                    B, _, _, _, keep, _, B1 = _fit_polished_coordinate_descent(
                        np.where(hidden, np.nan, Xc), start(), [True] * 3, Z, Z, 1e-6, 200, seed, 0,
                        return_weights=True, info=info)
                except DivergedFitError:
                    continue
                r1 = Xc - _generate_tensor(B1)
                live = ~hidden & (Xc != 0)
                scale = max(float(np.mean(r1[live] ** 2)), 1e-300)
                flag = hidden & (np.exp(-r1 ** 2 / scale) < info["tau"])
                for dim in range(3):
                    dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(~hidden, dim, -1).any(-1)
                    np.moveaxis(flag, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
                judged = hidden & ~flag
                keep_w = keep | judged
                R90 = _generate_tensor(B)
                Bw = _fit_weighted_coordinate_descent(np.where(keep_w, Xc, np.nan), [b.copy() for b in B], [True] * 3,
                                                      Z, Z, 1e-4, 200, seed, 0)[0]
                Rw = _generate_tensor(Bw)
                row.update(warm=nrmse(X, Rw, ~bad), warm_false=int((~keep_w & ~bad).sum()), warm_missed=int((keep_w & bad).sum()),
                           error=float(np.linalg.norm((Xc - R90)[judged]) / max(np.linalg.norm(Xc[judged]), 1e-300)))
                if Rc is not None:
                    both = keep_c & keep_w
                    row["agree"] = float(np.linalg.norm((Rc - Rw)[both]) / max(np.linalg.norm(Rw[both]), 1e-300))

cls = lambda v: "run-away" if v is None else ("good" if v < 0.1 else "poor")
print(f"{len(rows)} tensors, replicates 0 to {NREP - 1}\n")
for name, sel in (("all", rows), ("dense", [r for r in rows if not r["sparse"]]), ("sparse", [r for r in rows if r["sparse"]])):
    print(f"{name:6s} cold: {dict(Counter(cls(r['cold']) for r in sel))}  warm: {dict(Counter(cls(r['warm']) for r in sel))}")
    print(f"       (cold, warm): {dict(sorted(Counter((cls(r['cold']), cls(r['warm'])) for r in sel).items()))}")
both = [r for r in rows if r["cold"] is not None and r["warm"] is not None]
print("\nhonest entries masked, cold / warm, and planted outliers missed, cold / warm (medians)")
for sp in (False, True):
    for kd in ("none", "scattered", "fiber", "slice"):
        g = [r for r in both if r["sparse"] == sp and r["kind"] == kd]
        print(f"  {'sparse' if sp else 'dense':6s} {kd:9s} {np.median([r['cold_false'] for r in g]):5.0f} / {np.median([r['warm_false'] for r in g]):5.0f}"
              f"   {np.median([r['cold_missed'] for r in g]):3.0f} / {np.median([r['warm_missed'] for r in g]):3.0f}")
ag = np.array([r["agree"] for r in both])
poor = np.array([r["cold"] >= 0.1 or r["warm"] >= 0.1 for r in both])
warm_poor = np.array([r["warm"] >= 0.1 for r in both])
print(f"\nagreement, both good ({int((~poor).sum())}): median {np.median(ag[~poor]):.4f}, max {ag[~poor].max():.4f};"
      f" one poor at least ({int(poor.sum())}): min {ag[poor].min():.4f}, median {np.median(ag[poor]):.4f}")
acc = np.array([r["error"] <= 0.05 for r in both])
print(f"check alone: accepted {int(acc.sum())}, of which poor {int((acc & warm_poor).sum())}")
for cut in (0.05, 0.10):
    ok = acc & (ag <= cut)
    print(f"check and agreement <= {cut}: accepted {int(ok.sum())}, poor {int((ok & warm_poor).sum())},"
          f" good lost {int((acc & ~warm_poor).sum() - (ok & ~warm_poor).sum())}")
