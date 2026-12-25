"""Detection and reconstruction across rank misspecification.

True rank against fitted rank, crossed with data type (dense / sparse by
construction) and corruption geometry (scattered / column-filling), 20
replicates per cell, 120 x 25. For the fixed threshold and for the adaptive
rule: replicates that caught nothing, fits refused, and the worst NRMSE over
the honest entries; for the adaptive rule also the smallest share of planted
entries caught.

Run:  python 04_rank_design.py /path/to/enainem-repo
"""
from _harness import *

print("data    corruption  true fit | fixed: blind refused worst | adaptive: blind refused min caught worst")
for sparse in (False, True):
    for kind in ("scattered", "column"):
        for r_true in (3, 15):
            for r_fit in (3, 15):
                out = []
                for adapt in (False, True):
                    blind, refused, errs, caught = 0, 0, [], []
                    for rep in range(20):
                        X = generate(rep, r_true, sparse)
                        Xc, bad = corrupt(X, rep, kind)
                        m, fitted = robust_fit(Xc, r_fit, rep, adaptive_tau=adapt)
                        c = (m.outliers_ & bad).sum() / bad.sum()
                        caught.append(c)
                        blind += c == 0
                        if fitted is None:
                            refused += 1
                        else:
                            errs.append(nrmse(X, fitted, ~bad))
                    out.append((blind, refused, min(caught), max(errs)))
                f, a = out
                print(f"{'sparse' if sparse else 'dense ':6s}  {kind:10s} {r_true:4d} {r_fit:3d} |"
                      f" {f[0]:12d} {f[1]:7d} {f[3]:7.4f} | {a[0]:15d} {a[1]:7d} {100 * a[2]:9.0f}% {a[3]:7.4f}", flush=True)
