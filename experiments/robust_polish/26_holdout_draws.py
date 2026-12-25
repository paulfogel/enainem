"""Why the held-out check refuses good tensor fits, and what a second draw buys.

Design of 23_holdout_first.py (40 x 25 x 12, 16 cells). For every tensor the
check is run on three different draws of hidden entries, each a complete cold
robust fit on its own 90%; the first draw is the one of script 23. Recorded
for each draw:

  error      relative error on the hidden entries that are scored
  oracle     the same with the planted outliers removed (simulation only)
  left       planted outliers left among the scored entries
  emptied    lines holding a nonzero in the full tensor and none once the
             draw is hidden

A fit is "good" when the NRMSE of the final fit on honest entries is below
0.1, "truly good" below 0.02.

Run:  python 26_holdout_draws.py /path/to/repo [replicates]
"""
from collections import defaultdict
from scipy.stats import wilcoxon
from _harness import *
from enainem._common import _generate_tensor
from enainem._polish import _fit_polished_coordinate_descent, _HOLDOUT_CUT as CUT
from enainem._weighted import _fit_weighted_coordinate_descent

DIMS, HOLD, DRAWS = (40, 25, 12), 0.10, 3
Z = np.zeros(3)
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def rel(X, R, where):
    return float(np.linalg.norm((X - R)[where]) / max(np.linalg.norm(X[where]), 1e-300)) if where.any() else np.nan


def emptied(Xc, hidden):
    n = 0
    for dim in range(3):
        full = np.moveaxis(Xc != 0, dim, -1).any(-1)
        left = np.moveaxis((Xc != 0) & ~hidden, dim, -1).any(-1)
        n += int((full & ~left).sum())
    return n


fits = defaultdict(list)
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in (3, 15):
            for rep in range(NREP):
                X = generate(rep, rank, sparse, DIMS)
                Xc, bad = corrupt(X, rep, kind)
                seed = 20_000 + rep
                for s in range(DRAWS):
                    hidden = np.random.default_rng(777 + rep + 1000 * s).random(Xc.shape) < HOLD
                    row = dict(runaway=True, emptied=emptied(Xc, hidden))
                    fits[(sparse, kind, rank, rep)].append(row)
                    info = {}
                    try:
                        B, _, _, _, keep, _, B1 = _fit_polished_coordinate_descent(
                            np.where(hidden, np.nan, Xc), [np.ones((n, rank)) for n in DIMS], [True] * 3,
                            Z, Z, 1e-6, 200, seed, 0, return_weights=True, info=info)
                    except DivergedFitError:
                        continue
                    r1 = Xc - _generate_tensor(B1)
                    live = ~hidden & (Xc != 0)
                    scale = max(float(np.mean(r1[live] ** 2)), 1e-300)
                    flag = hidden & (np.exp(-r1 ** 2 / scale) < info["tau"])
                    for dim in range(3):
                        dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(~hidden, dim, -1).any(-1)
                        np.moveaxis(flag, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
                    R = _generate_tensor(B)
                    judged = hidden & ~flag
                    final = _fit_weighted_coordinate_descent(
                        np.where(keep | judged, Xc, np.nan), [b.copy() for b in B], [True] * 3,
                        Z, Z, 1e-4, 200, seed, 0)[0]
                    row.update(runaway=False, error=rel(Xc, R, judged), oracle=rel(Xc, R, judged & ~bad),
                               left=int((judged & bad).sum()), final=nrmse(X, _generate_tensor(final), ~bad))

keys = sorted(fits)
passes = lambda r: not r["runaway"] and r["error"] <= CUT
print(f"{len(keys)} tensors, {DRAWS} draws each, replicates 0 to {NREP - 1}, cut {CUT}\n")

first = [fits[k][0] for k in keys if not fits[k][0]["runaway"]]
refused_good = [r for r in first if not passes(r) and r["final"] < 0.1]
print("FIRST DRAW, good fits refused:", len(refused_good))
print("  with a planted outlier left in the score:", sum(r["left"] > 0 for r in refused_good))
print("  whose error falls to the cut once planted outliers are removed:", sum(r["oracle"] <= CUT for r in refused_good))
print("  on sparse tensors:", sum(k[0] for k in keys if not fits[k][0]["runaway"] and not passes(fits[k][0]) and fits[k][0]["final"] < 0.1),
      "| in cells without outliers:", sum(k[1] == "none" for k in keys if not fits[k][0]["runaway"] and not passes(fits[k][0]) and fits[k][0]["final"] < 0.1))
print("  truly good (final < 0.02):", sum(r["final"] < 0.02 for r in refused_good),
      "| between 0.02 and 0.1:", sum(r["final"] >= 0.02 for r in refused_good))


def outcome(f, draws):
    for r in f[:draws]:
        if passes(r):
            return r["final"]
    return None


print("\nUP TO n DRAWS (accept the first that passes)")
print("  draws  accepted  <0.02  0.02-0.1  poor | refused")
for draws in (1, 2, 3):
    q = [outcome(fits[k], draws) for k in keys]
    a = [x for x in q if x is not None]
    print(f"  {draws}      {len(a):4d}     {sum(x < 0.02 for x in a):4d}   {sum(0.02 <= x < 0.1 for x in a):4d}      {sum(x >= 0.1 for x in a):3d}  | {len(q) - len(a):4d}")
for name, sel in (("dense", [k for k in keys if not k[0]]), ("sparse", [k for k in keys if k[0]])):
    print(f"  {name}: refused with 1, 2, 3 draws:", [sum(outcome(fits[k], d) is None for k in sel) for d in (1, 2, 3)], "of", len(sel))

counts = defaultdict(int)
for k in keys:
    counts[sum(passes(r) for r in fits[k])] += 1
print("\ndraws passed out of 3 -> tensors:", dict(sorted(counts.items())))
maj = [fits[k] for k in keys if sum(passes(r) for r in fits[k]) >= 2]
q = [next(r["final"] for r in f if passes(r)) for f in maj]
print(f"majority rule (2 of 3): accepted {len(q)}, poor {sum(x >= 0.1 for x in q)}, refused {len(keys) - len(q)}")

mixed = [fits[k] for k in keys if k[0] and 0 < sum(passes(r) for r in fits[k]) < 3]
d = [np.mean([r["emptied"] for r in f if passes(r)]) - np.mean([r["emptied"] for r in f if not passes(r)]) for f in mixed]
print(f"\nLINES EMPTIED BY THE DRAW, {len(mixed)} sparse tensors whose draws disagree:")
print(f"  passing draws have fewer in {sum(x < 0 for x in d)}, more in {sum(x > 0 for x in d)}, the same in {sum(x == 0 for x in d)};"
      f" Wilcoxon signed-rank p = {wilcoxon(d).pvalue:.2f}")
for name, pick in (("first draw", lambda f: f[0]), ("fewest emptied lines", lambda f: min(f, key=lambda r: r["emptied"])),
                   ("most emptied lines", lambda f: max(f, key=lambda r: r["emptied"]))):
    ch = [pick(fits[k]) for k in keys]
    print(f"  one fit on the draw with {name:21s}: accepted {sum(passes(r) for r in ch)}, refused {sum(not passes(r) for r in ch)}")
