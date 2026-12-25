"""Can a regular fit on 90% tell whether the Target Polish is needed?

No Target Polish anywhere. 10% of the entries are hidden, the regular fit
(``robust=False``) runs on the rest, and it is scored on ALL the hidden
entries. Two scores:

  overall   relative error over the hidden entries
  by line   the same computed slice by slice (tensor) or row by row and
            column by column (matrix); the median over lines, then the
            largest of those medians over the modes

A tensor or matrix "passes" at or below 0.05. A clean one should pass and a
contaminated one should not. Outliers are set at `mag` times the largest
value. Timings of the fit on 90% and of the fit on all entries, warm from it
and cold, are given for the clean tensors.

Run:  python 28_regular_fit_first.py /path/to/repo tensor|matrix [replicates]
"""
import time
from _harness import *
from enainem._common import _generate_tensor
from enainem._hals import _fit_coordinate_descent
from enainem._init import _initialize_ntf
from enainem._weighted import _fit_weighted_coordinate_descent

WHAT = sys.argv[2] if len(sys.argv) > 2 else "tensor"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 20
DIMS = (40, 25, 12) if WHAT == "tensor" else (120, 25)
ND = len(DIMS)
Z = np.zeros(ND)


def contaminate(X, rep, kind, mag, n):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, n, replace=False)] = True
    elif kind == "fiber":
        ii, jj = np.unravel_index(rng.choice(X.shape[0] * X.shape[1], 120, replace=False), X.shape[:2])
        bad[ii, jj, :] = True
    elif kind == "slice":
        bad[:, :, rng.choice(X.shape[2], 1, replace=False)] = True
    elif kind == "column":
        bad[:, rng.choice(X.shape[1], n, replace=False)] = True
    Xc = X.copy()
    Xc[bad] = X.max() * mag
    return Xc, bad


def by_line(Xc, R, hidden):
    worst = 0.0
    for dim in range(ND):
        ax = tuple(a for a in range(ND) if a != dim)
        num = np.sqrt((((Xc - R) ** 2) * hidden).sum(axis=ax))
        den = np.sqrt(((Xc ** 2) * hidden).sum(axis=ax))
        worst = max(worst, float(np.median(num[den > 0] / den[den > 0])))
    return worst


if WHAT == "tensor":
    conds = ([("none", 0, 0)] + [("scattered", m, 160) for m in (3, 6, 12)] + [("fiber", m, 0) for m in (3, 6, 12)]
             + [("slice", m, 0) for m in (3, 6, 12)] + [("scattered", m, n) for n in (5, 20, 40) for m in (3, 12)])
else:
    conds = ([("none", 0, 0)] + [("scattered", m, 40) for m in (3, 12)]
             + [("column", m, n) for n in (3, 6) for m in (3, 6, 12, 20)])
name = lambda c: "none" if c[0] == "none" else (f"{c[0]} x{c[1]}" if c[2] == 0 else f"{c[0]} {c[2]} x{c[1]}")
rows = []
for sparse in (False, True):
    for c in conds:
        for rank in (3, 15):
            for rep in range(NREP):
                X = generate(rep, rank, sparse, DIMS)
                Xc, bad = contaminate(X, rep, *c)
                seed = 20_000 + rep
                hidden = np.random.default_rng(777 + rep).random(Xc.shape) < 0.10
                train = np.where(hidden, np.nan, Xc)
                t = time.perf_counter()
                B = _fit_weighted_coordinate_descent(train, _initialize_ntf(train, rank, None, "nndsvd", False, seed),
                                                     [True] * ND, Z, Z, 1e-6, 200, seed, 0)[0]
                t90 = time.perf_counter() - t
                R = recon(B)
                row = dict(sparse=sparse, cond=c, rank=rank, t90=t90,
                           overall=float(np.linalg.norm((Xc - R)[hidden]) / max(np.linalg.norm(Xc[hidden]), 1e-300)),
                           line=by_line(Xc, R, hidden), honest=nrmse(X, R, ~bad))
                if c[0] == "none":
                    t = time.perf_counter()
                    Bw = _fit_coordinate_descent(Xc, [b.copy() for b in B], [True] * ND, Z, Z, 1e-6, 200, seed, 0)[0]
                    row["t_warm"] = time.perf_counter() - t
                    t = time.perf_counter()
                    Bc = _fit_coordinate_descent(Xc, _initialize_ntf(Xc, rank, None, "nndsvd", False, seed),
                                                 [True] * ND, Z, Z, 1e-6, 200, seed, 0)[0]
                    row["t_cold"] = time.perf_counter() - t
                    row.update(warm=nrmse(X, recon(Bw), ~bad), cold=nrmse(X, recon(Bc), ~bad))
                rows.append(row)

n = 2 * NREP
print(f"{WHAT} {DIMS}, {len(rows)} fits, {n} per line (ranks 3 and 15, replicates 0 to {NREP - 1})\n")
print("condition           overall: min   median | by line: min   median | passing 0.05: overall  by line  both | poor among both")
for sparse in (False, True):
    print("sparse" if sparse else "dense")
    for c in conds:
        g = [r for r in rows if r["sparse"] == sparse and r["cond"] == c]
        o = np.array([r["overall"] for r in g])
        ln = np.array([r["line"] for r in g])
        b = (o <= 0.05) & (ln <= 0.05)
        print(f"  {name(c):17s} {o.min():12.3f} {np.median(o):8.3f} | {ln.min():12.3f} {np.median(ln):8.3f} |"
              f" {int((o <= 0.05).sum()):18d} {int((ln <= 0.05).sum()):8d} {int(b.sum()):5d} | {sum(r['honest'] >= 0.1 for r, k in zip(g, b) if k):3d}")
ct = [r for r in rows if r["cond"][0] != "none"]
print(f"\ncontaminated passing, of {len(ct)}: overall {sum(r['overall'] <= 0.05 for r in ct)},"
      f" by line {sum(r['line'] <= 0.05 for r in ct)}, both {sum(r['overall'] <= 0.05 and r['line'] <= 0.05 for r in ct)}")
cl = [r for r in rows if r["cond"][0] == "none"]
print("\nclean, median time in ms: fit on 90% | all entries warm | all entries cold ; good fits warm, cold")
for sparse in (False, True):
    for rank in (3, 15):
        g = [r for r in cl if r["sparse"] == sparse and r["rank"] == rank]
        print(f"  {'sparse' if sparse else 'dense':6s} r{rank:<2d} {1000 * np.median([r['t90'] for r in g]):7.0f} | {1000 * np.median([r['t_warm'] for r in g]):5.0f} |"
              f" {1000 * np.median([r['t_cold'] for r in g]):5.0f} ; {sum(r['warm'] < 0.1 for r in g)}, {sum(r['cold'] < 0.1 for r in g)} of {len(g)}")
