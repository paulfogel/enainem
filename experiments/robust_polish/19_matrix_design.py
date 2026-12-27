"""The matrix design on the shipped code: fixed threshold against adaptive.

Per cell, 20 replicates: fits refused, replicates that caught nothing, the
smallest share of planted entries caught, replicates with incomplete
detection, median and worst NRMSE on the honest entries, honest entries
flagged, and how often the adaptive rule left its first rung.

Run:  python 19_matrix_design.py /path/to/repo [design|heldout|short|all]
"""
from _harness import *
def cell(label, sparse, kind, rank=3, mag=12.0, n_cols=3, dims=(120, 25)):
    for arm, adapt in (("fixed", False), ("adaptive", True)):
        blind, caught, errs, refused, flagged, moved = 0, [], [], 0, [], 0
        for rep in range(20):
            X = generate(rep, rank, sparse, dims); Xc, bad = corrupt(X, rep, kind, mag, n_cols)
            m, fitted = robust_fit(Xc, rank, rep, adaptive_tau=adapt)
            if fitted is None: refused += 1; continue
            errs.append(nrmse(X, fitted, ~bad)); flagged.append(int((m.outliers_ & ~bad).sum())); moved += m.tau_ != 0.1          # the default first rung for a matrix
            if kind != "none":
                c = (m.outliers_ & bad).sum() / bad.sum(); caught.append(c); blind += c == 0
        mc = f"{100*min(caught):5.1f}%" if caught else "   -  "
        inc = sum(c < 1 for c in caught)
        print(f"{label:22s} {arm:8s} refused {refused:2d} | blind {blind:2d}  min caught {mc}  incomplete {inc:2d} | NRMSE med {np.median(errs):.4f} worst {max(errs):8.4f}  >0.1: {sum(e > 0.1 for e in errs):2d} | honest flagged med {int(np.median(flagged)):4d} | rule moved {moved:2d}", flush=True)
which = sys.argv[2] if len(sys.argv) > 2 else "all"
if which in ("all", "design"):
    cell("dense/scattered", False, "scattered"); cell("sparse/scattered", True, "scattered")
    cell("dense/column 12%", False, "column"); cell("sparse/column 12%", True, "column")
    cell("dense/clean", False, "none"); cell("sparse/clean", True, "none")
if which in ("all", "heldout"):
    cell("dense/column 24%", False, "column", n_cols=6); cell("sparse/column 24%", True, "column", n_cols=6)
    for mag in (3.0, 6.0, 20.0): cell(f"sparse/column {mag:g}x", True, "column", mag=mag)
    cell("dense/column r15", False, "column", rank=15); cell("sparse/column r15", True, "column", rank=15)
if which in ("all", "short"):
    cell("clean 600x5 r2", False, "none", rank=2, dims=(600, 5)); cell("clean 1000x3 r2", False, "none", rank=2, dims=(1000, 3)); cell("clean 1500x2 r1", False, "none", rank=1, dims=(1500, 2))
    cell("clean dense r15", False, "none", rank=15); cell("clean sparse r15", True, "none", rank=15)
