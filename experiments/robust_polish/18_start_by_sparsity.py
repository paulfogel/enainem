"""Start of the second-stage fit across sparsity levels.

120 x 25 matrices, true and fitted rank 3 and 15, a share of the factor
entries zeroed, scattered or column outliers at 12 times the maximum.
EnAInem(robust=True, init=...) for the three starts of the second stage.
Per cell: share of zero entries in the data, then for each start the NRMSE
on honest entries (median / worst over the replicates) and the number of
fits above 0.1. A refused fit is counted with those.

Run:  python 18_start_by_sparsity.py /path/to/repo [replicates]
"""
from _harness import *
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 20
STARTS = ("nndsvd", "nndsvda", "random")
print(f"{NREP} replicates; second stage from: " + " | ".join(STARTS))
print("zeroed  rank  outliers   zero share | " + " | ".join(" median   worst  >0.1" for _ in STARTS))
for zeroed in (0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9):
    for rank in (3, 15):
        for kind in ("scattered", "column"):
            cells, share = [], []
            for start in STARTS:
                errors = []
                for rep in range(NREP):
                    X = generate(rep, rank, True, zero_frac=zeroed)
                    Xc, bad = corrupt(X, rep, kind)
                    share.append((X == 0).mean())
                    model, fitted = robust_fit(Xc, rank, rep, init=start)
                    errors.append(np.inf if fitted is None else nrmse(X, fitted, ~bad))
                cells.append(f"{np.median(errors):7.4f} {max(errors):7.4f} {sum(e > 0.1 for e in errors):5d}")
            print(f"{zeroed:5.1f} {rank:5d}  {kind:9s} {100 * np.mean(share):9.1f}% | " + " | ".join(cells), flush=True)
