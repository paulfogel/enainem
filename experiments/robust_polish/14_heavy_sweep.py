"""Sensitivity of the concentration rule to HEAVY. 25 Dec 2026.

HEAVY = 0.90 was chosen by hand on the design that had just defeated two
earlier rules. The question is not whether 0.90 works -- script 11 showed it
does -- but whether it sits on a PLATEAU or a knife-edge. A constant that only
works in a narrow band is the gap rule of Section 6.3 again, which passed on
its own grid and transferred nowhere.

Swept over conditions the rule was built on AND held out from:

  clean dense/sparse        -- must not over-trim (tau=1e-2 gives 145 / 65)
  scattered dense/sparse    -- must never trigger
  column 12%  dense/sparse  -- the design (fixed tau: 0 and 8 blind)
  column 24%  dense/sparse  -- held out (fixed tau: 20 and 20 blind)
  column 3x   sparse        -- held out magnitude (fixed tau: 7 blind)

Read the table by column: a good HEAVY gives 0 blind across every corrupted
row and leaves the clean rows at 145 / 65.

Run:  python 14_heavy_sweep.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVIES = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]
N_SCATTER = 40


def generate(rep, sparse, rank=3, zero_frac=0.70):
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


def corrupt(X, rep, kind, mag, n_cols):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "none":
        return X.copy(), bad
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    else:
        bad[:, rng.choice(COLS, n_cols, replace=False)] = True
    Xc = X.copy(); Xc[bad] = X.max() * mag
    return Xc, bad


def conc(mask, observed, heavy):
    obs = observed.sum(axis=0)
    hit = (mask & observed).sum(axis=0)
    frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
    return int(((frac >= heavy) & (obs > 0)).sum())


CELLS = [("clean",      False, "none",      12.0, 3),
         ("clean",      True,  "none",      12.0, 3),
         ("scattered",  False, "scattered", 12.0, 3),
         ("scattered",  True,  "scattered", 12.0, 3),
         ("col 12%",    False, "column",    12.0, 3),
         ("col 12%",    True,  "column",    12.0, 3),
         ("col 24%",    False, "column",    12.0, 6),
         ("col 24%",    True,  "column",    12.0, 6),
         ("col 3x",     True,  "column",     3.0, 3)]

# masks are independent of HEAVY, so compute them once per cell and reuse
print("caching masks ...", flush=True)
cache = {}
for label, sparse, kind, mag, n_cols in CELLS:
    key = (label, sparse)
    cache[key] = []
    for rep in range(N_REP):
        X = generate(rep, sparse)
        Xc, bad = corrupt(X, rep, kind, mag, n_cols)
        observed = ~np.isnan(Xc)
        masks = []
        for tau in TAUS:
            m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                        random_state=20_000 + rep)
            m.fit_transform(Xc)
            masks.append(m.outliers_.copy())
        cache[key].append((masks, bad, observed, kind))

hdr = f"{'HEAVY':>6s} | " + " ".join(
    f"{lab + ('/s' if sp else '/d'):>10s}" for lab, sp, *_ in CELLS)
print("\nblind replicates out of 20 (clean rows show median entries trimmed)\n")
print(hdr); print("-" * len(hdr))
for heavy in HEAVIES:
    out = []
    for label, sparse, kind, mag, n_cols in CELLS:
        vals = []
        for masks, bad, observed, k in cache[(label, sparse)]:
            i, c_prev = 0, conc(masks[0], observed, heavy)
            for j in range(1, len(masks)):
                c = conc(masks[j], observed, heavy)
                if c > c_prev:
                    i, c_prev = j, c
                else:
                    break
            vals.append(int(masks[i].sum()) if k == "none"
                        else int((masks[i] & bad).sum() == 0))
        out.append(f"{int(np.median(vals)):10d}" if kind == "none"
                   else f"{sum(vals):10d}")
    print(f"{heavy:6.2f} | " + " ".join(out))
print("\nclean columns are TRIMMED COUNTS (tau=1e-2 baseline: 145 dense, 65 sparse);")
print("all others are BLIND COUNTS, where 0 is success.")
print("fixed tau=1e-2 for comparison: col12% 0/8, col24% 20/20, col3x 7")
