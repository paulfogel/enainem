"""Threshold sweep on the design of 04_rank_design.py, 25 Dec 2026.

Shares 04's generators, corruption and seeds exactly, so the tau = 1e-2 row
reproduces 04's rank-3/3 rows. Reports, per cell, the number of replicates
detecting nothing, and separately the trimming cost on UNCONTAMINATED data.

Run:  python 05_tau_sweep.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem, DivergedFitError

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from importlib import import_module
rd = import_module("04_rank_design") if False else None   # keep lint quiet

N_REP, ROWS, COLS = 20, 120, 25
MAG, N_SCATTER, N_COLS = 12.0, 40, 3
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]


def generate(rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep)
    factors = []
    for dim in (ROWS, COLS):
        A = rng.exponential(size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = factors[0] @ factors[1].T
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[support].mean() * rng.random(X.shape) * support, 0.0)


def corrupt(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    else:
        bad[:, rng.choice(COLS, N_COLS, replace=False)] = True
    Xc = X.copy(); Xc[bad] = X.max() * MAG
    return Xc, bad


print("Blind replicates out of %d, rank 3 fitted to rank-3 data\n" % N_REP)
print(f"{'tau':>7s} " + " ".join(f"{d+'/'+k:>18s}"
      for d in ("dense", "sparse") for k in ("scattered", "column")))
for tau in TAUS:
    row = []
    for sparse in (False, True):
        for kind in ("scattered", "column"):
            blind = 0
            for rep in range(N_REP):
                X = generate(rep, 3, sparse)
                Xc, bad = corrupt(X, rep, kind)
                m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                            random_state=20_000 + rep)
                try:
                    m.fit_transform(Xc)
                except DivergedFitError:
                    pass                  # refused fit: the mask is still set
                blind += (m.outliers_ & bad).sum() == 0
            row.append(f"{blind:18d}")
    print(f"{tau:7.2f} " + " ".join(row))

print("\nTrimming on UNCONTAMINATED data (median entries flagged over %d reps)\n" % N_REP)
print(f"{'tau':>7s} {'dense':>12s} {'sparse':>12s}")
for tau in TAUS:
    counts = []
    for sparse in (False, True):
        per_rep = []
        for rep in range(N_REP):
            X = generate(rep, 3, sparse)
            m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                        random_state=20_000 + rep)
            m.fit_transform(X)
            per_rep.append(int(m.outliers_.sum()))
        counts.append(int(np.median(per_rep)))
    print(f"{tau:7.2f} {counts[0]:12d} {counts[1]:12d}")
