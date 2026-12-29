"""The polished target against the usual blend with the current fit.

The first stage fits fast-HALS to a blend of the data and a filler, mixed by
the CIM weight G of each entry:  G * X + (1 - G) * filler.  In the Target
Polish the filler is a central value of the data.  The usual way to turn a
weighted least-squares fit into an unweighted one uses the current fit as the
filler.  Three first stages are compared, everything else being the estimator
as released (same weights and scale, same threshold and rule, same second
stage):

  central value            the Target Polish
  current fit              filler = current fit, target refreshed by the
                           rule of the package
  current fit, every sweep filler = current fit, target refreshed at every
                           sweep

The package is not changed.  The script rewrites three lines of the first
stage in memory (and adds lines that keep the first-stage factors and the
mask); it stops if those lines are not found exactly once.

Per cell and first stage, over the replicates:
  detected    share of the injected entries set aside, smallest / median;
              then the number of replicates where all of them are set aside
  flagged     clean entries set aside, median
  stage 1     NRMSE on the clean entries of the first-stage factors,
              median / worst
  final       the same after the second stage, median / worst over the
              fits that were not refused
  ref.        fits refused
  sweeps      first-stage sweeps, median;  refr.  target refreshes, median
  time        seconds, median

Run:  python 20_blend_with_fit.py /path/to/repo [replicates]
"""
import time
from _harness import *
import enainem.core as CORE
import enainem._polish as P

NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10

EDITS = [
    ("        DX_strided = avg * (1 - D_strided) + D_strided * X[strided]\n",
     "        DX_strided = (avg if _FILL == 'center' else _generate_tensor(B_strided))"
     " * (1 - D_strided) + D_strided * X[strided]\n"),
    ("        if target_change > target_polish_threshold:\n",
     "        if _EVERY or target_change > target_polish_threshold:\n"
     "            _KEPT['refreshes'] = _KEPT.get('refreshes', 0) + 1\n"),
    ("            DX = avg * (1 - D) + D * X\n",
     "            DX = (avg if _FILL == 'center' else _generate_tensor(B)) * (1 - D) + D * X\n"),
    ("    B_stage1 = [b.copy() for b in B]\n",
     "    B_stage1 = [b.copy() for b in B]\n"
     "    _KEPT['B'] = B_stage1; _KEPT['sweeps'] = n_iter\n"),
    ("    masked = np.where(keep, X, np.nan)\n",
     "    masked = np.where(keep, X, np.nan)\n    _KEPT['keep'] = keep\n"),
]
with open(P.__file__, newline=None) as fh:
    source = fh.read()
for old, new in EDITS:
    if source.count(old) != 1:
        sys.exit("35: the first stage of _polish.py has changed; line not found once:\n" + old)
    source = source.replace(old, new)
P._FILL, P._EVERY, P._KEPT = "center", False, {}
exec(compile(source, P.__file__, "exec"), P.__dict__)
CORE._fit_polished_coordinate_descent = P._fit_polished_coordinate_descent
CORE._fit_verified_polished = P._fit_verified_polished

VARIANTS = [("central value", "center", False),
            ("current fit", "fit", False),
            ("current fit, every sweep", "fit", True)]
CELLS = [((120, 25), 3, "scattered"), ((120, 25), 3, "column"), ((120, 25), 3, "none"),
         ((120, 25), 15, "scattered"), ((120, 25), 15, "column"),
         ((40, 25, 12), 3, "scattered"), ((40, 25, 12), 3, "fiber")]


def one(Xc, X, bad, rank, rep, fill, every):
    P._FILL, P._EVERY = fill, every
    P._KEPT.clear()
    start = time.perf_counter()
    model, fitted = robust_fit(Xc, rank, rep)
    seconds = time.perf_counter() - start
    keep = P._KEPT["keep"]
    return dict(
        detected=float((~keep)[bad].mean()) if bad.any() else np.nan,
        flagged=int((~keep & ~bad).sum()),
        stage1=nrmse(X, recon(P._KEPT["B"]), ~bad),
        final=np.nan if fitted is None else nrmse(X, fitted, ~bad),
        refused=fitted is None, sweeps=P._KEPT["sweeps"],
        refreshes=P._KEPT.get("refreshes", 0), seconds=seconds)


def med(values):
    values = [v for v in values if not np.isnan(v)]
    return np.median(values) if values else np.nan


print(f"{NREP} replicates per cell; outliers at 12 times the largest clean value")
print(f"{'first stage':25s} | {'detected':>11s}  all | {'flagged':>7s} | {'stage 1':>13s} | "
      f"{'final':>13s} | ref. | sweeps | refr. |  time")
for dims, rank, kind in CELLS:
    for sparse in (False, True):
        shape = "x".join(map(str, dims))
        print(f"-- {shape}, rank {rank}, {'sparse' if sparse else 'dense'}, {kind}")
        for name, fill, every in VARIANTS:
            rows = []
            for rep in range(NREP):
                X = generate(rep, rank, sparse, dims=dims)
                Xc, bad = corrupt(X, rep, kind)
                rows.append(one(Xc, X, bad, rank, rep, fill, every))
            col = lambda key: [r[key] for r in rows]
            det = col("detected")
            det_text = ("          -    -" if kind == "none" else
                        f"{np.min(det):5.3f}/{np.median(det):5.3f} {sum(d == 1.0 for d in det):4d}")
            fin = [v for v in col("final") if not np.isnan(v)]
            fin_text = "            -" if not fin else f"{np.median(fin):6.4f}/{np.max(fin):6.4f}"
            print(f"{name:25s} | {det_text} | {np.median(col('flagged')):7.1f} | "
                  f"{np.median(col('stage1')):6.4f}/{np.max(col('stage1')):6.4f} | {fin_text} | "
                  f"{sum(col('refused')):4d} | {np.median(col('sweeps')):6.1f} | "
                  f"{np.median(col('refreshes')):5.1f} | {np.median(col('seconds')):5.3f}")
P._FILL, P._EVERY = "center", False
