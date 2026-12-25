"""The concentration constant on the shipped rule.

Sweeps the masked fraction at which a fiber counts as concentrated. Clean
cells: median entries trimmed. Other cells: replicates of 20 that caught
nothing, then replicates with incomplete detection, then worst NRMSE.

Run:  python 21_kappa_sweep.py /path/to/repo
"""
from _harness import *
import enainem._polish as P

CELLS = [("clean/d", False, "none", 12., 3), ("clean/s", True, "none", 12., 3),
         ("col12/d", False, "column", 12., 3), ("col12/s", True, "column", 12., 3),
         ("col24/d", False, "column", 12., 6), ("col24/s", True, "column", 12., 6),
         ("col3x/s", True, "column", 3., 3)]
print("kappa  " + "  ".join(f"{c[0]:>16s}" for c in CELLS))
for kappa in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00):
    P._CONCENTRATED = kappa
    P._concentration.__defaults__ = (kappa,)
    P._complete_lines.__defaults__ = (kappa,)
    row = []
    for _, sparse, kind, mag, n_cols in CELLS:
        trimmed, blind, incomplete, errs = [], 0, 0, []
        for rep in range(20):
            X = generate(rep, 3, sparse)
            Xc, bad = corrupt(X, rep, kind, mag, n_cols)
            m, fitted = robust_fit(Xc, 3, rep)
            trimmed.append(int(m.outliers_.sum()))
            if kind != "none":
                caught = int((m.outliers_ & bad).sum())
                blind += caught == 0
                incomplete += caught < bad.sum()
            if fitted is not None:
                errs.append(nrmse(X, fitted, ~bad))
        row.append(f"{int(np.median(trimmed)):16d}" if kind == "none"
                   else f"{blind:3d} {incomplete:3d} {max(errs):8.4f}")
    print(f"{kappa:.2f}   " + "  ".join(row), flush=True)
