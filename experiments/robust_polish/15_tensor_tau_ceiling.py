"""Is the three-way sparse failure reachable by ANY tau? 25 Dec 2026.

Script 13 showed the concentration rule cannot fix it, because the detector
finds nothing at the first rung and there is no concentration to grow. That
leaves the prior question unanswered: is the failure a THRESHOLD problem at
all? If some tau on a wide ladder fixes it, an adaptive rule with a better
signal could in principle get there. If no tau does, the failure is structural
and no threshold rule can help -- which would settle it.
"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np
from enainem import EnAInem

DIMS, N_REP, MAG = (40, 25, 12), 20, 12.0
N_FIBERS, N_SLICES = 120, 1
TAUS = [1e-2, 3e-2, 1e-1, 2e-1, 3e-1, 5e-1]

def generate(rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep); F = []
    for d in DIMS:
        A = rng.exponential(size=(d, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            e = A.sum(1) == 0
            A[e, rng.integers(rank, size=e.sum())] = rng.exponential(size=e.sum())
        F.append(A)
    X = np.einsum("ir,jr,kr->ijk", *F)
    sup = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[sup].mean() * rng.random(X.shape) * sup, 0.0)

def corrupt(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "fiber":
        flat = rng.choice(DIMS[0]*DIMS[1], N_FIBERS, replace=False)
        ii, jj = np.unravel_index(flat, (DIMS[0], DIMS[1])); bad[ii, jj, :] = True
    else:
        for k in rng.choice(DIMS[2], N_SLICES, replace=False): bad[:, :, k] = True
    Xc = X.copy(); Xc[bad] = X.max()*MAG
    return Xc, bad

print("sparse three-way, rank 3, blind replicates out of 20\n")
print(f"{'tau':>7s} {'fiber':>8s} {'slice':>8s} | {'fiber trim':>11s} {'slice trim':>11s}")
for tau in TAUS:
    row = {}
    for kind in ("fiber", "slice"):
        blind, trim = 0, []
        for rep in range(N_REP):
            X = generate(rep, 3, True)
            Xc, bad = corrupt(X, rep, kind)
            m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                        random_state=20_000+rep)
            m.fit_transform(Xc)
            blind += (m.outliers_ & bad).sum() == 0
            trim.append(int(m.outliers_.sum()))
        row[kind] = (blind, int(np.median(trim)))
    print(f"{tau:7.2f} {row['fiber'][0]:8d} {row['slice'][0]:8d} | "
          f"{row['fiber'][1]:11d} {row['slice'][1]:11d}")
