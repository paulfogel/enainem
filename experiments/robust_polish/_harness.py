"""Shared pieces for the measurements on the corrected code."""
import sys, warnings
import numpy as np
REPO = sys.argv[1] if len(sys.argv) > 1 else "../.."
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
from enainem import EnAInem
from enainem._common import DivergedFitError

def generate(rep, rank, sparse, dims=(120, 25), zero_frac=0.70):
    rng = np.random.default_rng(rep); factors = []
    for dim in dims:
        A = rng.exponential(size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = (factors[0] @ factors[1].T if len(dims) == 2 else np.einsum("ir,jr,kr->ijk", *factors))
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[support].mean() * rng.random(X.shape) * support, 0.0)

def corrupt(X, rep, kind, mag=12.0, n_cols=3):
    rng = np.random.default_rng(10_000 + rep); bad = np.zeros(X.shape, bool)
    if kind == "none": return X.copy(), bad
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, 160 if X.ndim == 3 else 40, replace=False)] = True
    elif kind == "column":
        bad[:, rng.choice(X.shape[1], n_cols, replace=False)] = True
    elif kind == "fiber":
        flat = rng.choice(X.shape[0] * X.shape[1], 120, replace=False)
        ii, jj = np.unravel_index(flat, X.shape[:2]); bad[ii, jj, :] = True
    else:
        for k in rng.choice(X.shape[2], 1, replace=False): bad[:, :, k] = True
    Xc = X.copy(); Xc[bad] = X.max() * mag
    return Xc, bad

def recon(B):
    return B[0] @ B[1].T if len(B) == 2 else np.einsum("ir,jr,kr->ijk", *B)

def robust_fit(Xc, rank, rep, **kw):
    """Returns (model, fitted) or (model, None) when the fit is refused."""
    m = EnAInem(n_components=rank, robust=True, random_state=20_000 + rep, **kw)
    try:
        out = m.fit_transform(Xc)
    except DivergedFitError:
        return m, None
    return m, recon(out["B"])

def nrmse(X, fitted, honest):
    return float(np.sqrt(((X[honest] - fitted[honest]) ** 2).mean()) / X[honest].std())
