"""The control that settled the multiplicative stage 2, 24 Dec 2026.

Four arms on the SAME stage-1 output, so only stage 2 differs:
  stage 1 alone | masked cold (current) | multiplicative warm | multiplicative cold

The original comparison that retired the multiplicative refit changed two
things at once -- multiplicative to masked AND warm to cold -- and cold
starting alone is worth a factor of 30, so it did not establish what it was
taken to. This separates them.

Needs `return_weights=True` for B_stage1: the solver's returned B is the
REFIT's factors, not the detector's. Reading out[0] as stage 1 produces a
result that looks like "stage 2 contributes nothing"; it is measuring the
refit twice.

The detector runs as shipped (adaptive threshold); pass `fixed` as second
argument for the fixed threshold. Only the masked-cold arm depends on it.

Run:  python 01_multiplicative_control.py /path/to/enainem-repo [fixed]
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
ADAPTIVE = not (len(sys.argv) > 2 and sys.argv[2] == "fixed")
sys.path.insert(0, REPO); sys.path.insert(0, f"{REPO}/experiments/robust_polish")
import numpy as np
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent
from enainem._init import _initialize_ntf
from enainem._common import _generate_tensor
from retired_stage2 import retired_weighted_refit

SOL = dict(update=[True, True], l1_reg=np.zeros(2), l2_reg=np.zeros(2),
           tol=1e-6, random_state=0, verbose=0)

def gen(rep, rank=3, sparse=False, frac=0.70):
    rng = np.random.default_rng(rep)
    F = []
    for d in (120, 25):
        A = rng.exponential(size=(d, rank))
        if sparse:
            A[rng.random(A.shape) < frac] = 0.0
            A[A.sum(1) == 0, rng.integers(rank)] = rng.exponential()
        F.append(A)
    X = F[0] @ F[1].T
    nz = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[nz].mean() * rng.random(X.shape) * nz, 0)

def nrmse(X, rec, bad):
    return np.sqrt(((X[~bad] - rec[~bad])**2).mean()) / X[~bad].std()

print(f"{'data':7s} {'kind':5s} {'stage 1':>17s} {'masked cold':>17s} "
      f"{'mult warm':>17s} {'mult cold':>17s}")
for sparse in (False, True):
    for kind in ("scat", "col"):
        acc = {k: [] for k in ("s1", "mc", "mw", "md")}
        for rep in range(10):
            X = gen(rep, sparse=sparse)
            rr = np.random.default_rng(100 + rep)
            bad = np.zeros(X.shape, bool)
            if kind == "scat":
                bad.ravel()[rr.choice(X.size, 40, replace=False)] = True
            else:
                bad[:, rr.choice(25, 3, replace=False)] = True
            Xc = X.copy(); Xc[bad] = X.max() * 12
            B0 = [np.ones((Xc.shape[0], 3)), np.ones((Xc.shape[1], 3))]
            out = _fit_polished_coordinate_descent(
                Xc, B0, update=[True, True], l1_reg=np.zeros(2), l2_reg=np.zeros(2),
                tol=1e-6, max_iter=200, random_state=1000 + rep, verbose=0,
                return_weights=True, adaptive_tau=ADAPTIVE)
            Brefit, keep, D, Bs1 = out[0], out[-3], out[-2], out[-1]
            acc["s1"].append(nrmse(X, _generate_tensor(Bs1), bad))
            acc["mc"].append(nrmse(X, _generate_tensor(Brefit), bad))
            strided = tuple(slice(None) for _ in range(Xc.ndim))
            o = retired_weighted_refit(Xc, [b.copy() for b in Bs1], [True, True],
                                       np.zeros(2), np.zeros(2), 1e-6, 200, 0, 0, strided, D)
            acc["mw"].append(nrmse(X, _generate_tensor(o[0]), bad))
            g = np.random.default_rng(5000 + rep)
            cold = [g.random((Xc.shape[0], 3)) + .1, g.random((Xc.shape[1], 3)) + .1]
            o2 = retired_weighted_refit(Xc, cold, [True, True], np.zeros(2), np.zeros(2),
                                        1e-6, 200, 0, 0, strided, D)
            acc["md"].append(nrmse(X, _generate_tensor(o2[0]), bad))
        c = lambda k: f"{np.median(acc[k]):.4f}/{max(acc[k]):.4f}"
        print(f"{'sparse' if sparse else 'dense':7s} {kind:5s} {c('s1'):>17s} "
              f"{c('mc'):>17s} {c('mw'):>17s} {c('md'):>17s}", flush=True)
print("threshold:", "adaptive" if ADAPTIVE else "fixed")
