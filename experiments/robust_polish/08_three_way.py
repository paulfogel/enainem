"""Does the detection failure transfer to three-way data? 25 Dec 2026.

The matrix study's one failure is sparse data corrupted along whole COLUMNS:
a filled column is rank-one and compactly representable, so a component is
spent on it and its residuals never become extreme. Three-way data has
geometries with no matrix analogue, so the failure does not obviously carry
over -- and the paper's main empirical claim is about where the method fails.

Three geometries, matched to the matrix study's 1.3% (scattered) and ~12%
(structured) contamination rates:
  scattered  -- entries at uniformly random positions
  fiber      -- whole mode-2 fibers X[i, j, :], the thin analogue of a column
  slice      -- whole slices X[:, :, k], the compact analogue of a column

Run:  python 08_three_way.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

DIMS = (40, 25, 12)          # 12,000 entries, as 120 x 25 is 3,000
N_REP = 20
MAG = 12.0
N_SCATTER = 160              # 1.3%, as 40 of 3,000
N_FIBERS = 120               # 120 x 12 = 1,440 entries, 12%
N_SLICES = 1                 # 40 x 25 = 1,000 entries, 8.3%


def generate(rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep)
    factors = []
    for dim in DIMS:
        A = rng.exponential(size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = np.einsum("ir,jr,kr->ijk", *factors)
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    noise = 0.02 * X[support].mean() * rng.random(X.shape) * support
    return np.maximum(X + noise, 0.0)


def corrupt(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    elif kind == "fiber":
        flat = rng.choice(DIMS[0] * DIMS[1], N_FIBERS, replace=False)
        ii, jj = np.unravel_index(flat, (DIMS[0], DIMS[1]))
        bad[ii, jj, :] = True
    else:                                     # slice
        for k in rng.choice(DIMS[2], N_SLICES, replace=False):
            bad[:, :, k] = True
    Xc = X.copy()
    Xc[bad] = X.max() * MAG
    return Xc, bad


print(f"three-way {DIMS[0]} x {DIMS[1]} x {DIMS[2]}, {N_REP} replicates\n")
print(f"{'data':7s} {'corruption':11s} {'true':>5s} {'fit':>4s} {'blind':>6s} "
      f"{'min caught':>11s} {'worst NRMSE':>12s} {'max false':>10s} {'%bad':>6s}")
for sparse in (False, True):
    for kind in ("scattered", "fiber", "slice"):
        for r_true, r_fit in ((3, 3), (3, 15)):
            blind, caught, errs, false_pos, frac = 0, [], [], [], []
            for rep in range(N_REP):
                X = generate(rep, r_true, sparse)
                Xc, bad = corrupt(X, rep, kind)
                frac.append(100.0 * bad.sum() / bad.size)
                model = EnAInem(n_components=r_fit, robust=True, adaptive_tau=False,
                                random_state=20_000 + rep)
                out = model.fit_transform(Xc)
                fitted = np.einsum("ir,jr,kr->ijk", *out["B"])
                flagged = model.outliers_
                pct = 100.0 * (flagged & bad).sum() / bad.sum()
                caught.append(pct)
                blind += pct == 0.0
                false_pos.append(int((flagged & ~bad).sum()))
                honest = ~bad
                errs.append(np.sqrt(((X[honest] - fitted[honest]) ** 2).mean())
                            / X[honest].std())
            print(f"{'sparse' if sparse else 'dense':7s} {kind:11s} {r_true:5d} "
                  f"{r_fit:4d} {blind:6d} {min(caught):10.0f}% {max(errs):12.4f} "
                  f"{max(false_pos):10d} {np.mean(frac):5.1f}%")
