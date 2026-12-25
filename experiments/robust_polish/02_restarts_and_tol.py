"""Restarts and the refit tolerance, 24 Dec 2026.

Three questions, in order:
  (a) is the bad replicate a bad basin or an unconverged fit?  -- basin
  (b) does relaxing the refit tolerance cost accuracy?          -- not to 1e-4
  (c) does n_restarts fix it through the public API?            -- yes

Run:  python 02_restarts_and_tol.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _fit_weighted_coordinate_descent
from enainem._init import _initialize_ntf

def gen(rep, rank=3, sparse=True, frac=0.70):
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

def case(rep, sparse, kind):
    X = gen(rep, sparse=sparse)
    rr = np.random.default_rng(100 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scat":
        bad.ravel()[rr.choice(X.size, 40, replace=False)] = True
    else:
        bad[:, rr.choice(25, 3, replace=False)] = True
    Xc = X.copy(); Xc[bad] = X.max() * 12
    return X, Xc, bad

SOL = dict(update=[True, True], l1_reg=np.zeros(2), l2_reg=np.zeros(2),
           random_state=0, verbose=0)

masks = []
for rep in range(20):
    X, Xc, bad = case(rep, True, "scat")
    B0 = [np.ones((Xc.shape[0], 3)), np.ones((Xc.shape[1], 3))]
    *_, keep = _fit_polished_coordinate_descent(
        Xc, B0, update=[True, True], l1_reg=np.zeros(2), l2_reg=np.zeros(2),
        tol=1e-6, max_iter=200, random_state=1000 + rep, verbose=0, return_mask=True)
    masks.append((X, Xc, bad, keep))

def refit(Xc, keep, tol, seed=None, max_iter=200):
    if seed is None:
        st = _initialize_ntf(np.where(keep, Xc, np.nan), 3, None, "nndsvd", False, 0)
    else:
        g = np.random.default_rng(seed)
        st = [g.random((Xc.shape[0], 3)) + .1, g.random((Xc.shape[1], 3)) + .1]
    o = _fit_weighted_coordinate_descent(np.where(keep, Xc, np.nan),
                                        [b.copy() for b in st], tol=tol,
                                        max_iter=max_iter, **SOL)
    return o[0], o[1]

def nr(X, rec, bad):
    return np.sqrt(((X[~bad]-rec[~bad])**2).mean())/X[~bad].std()

print("(a) basin or budget -- more iteration on the same masks")
print(f"{'max_iter':>9s} {'median':>9s} {'worst':>9s}")
for mi in (200, 2000, 8000):
    es = [nr(X, (lambda f: f[0] @ f[1].T)(refit(Xc, keep, 1e-6, max_iter=mi)[0]), bad)
          for X, Xc, bad, keep in masks]
    print(f"{mi:9d} {np.median(es):9.4f} {max(es):9.4f}")
print("   expected: 0.0037/0.0795, 0.0037/0.0795, 0.0037/0.0771 -- a basin\n")

print("(b) refit tolerance, one fit and five restarts")
print(f"{'tol':>8s} {'1 fit med/worst':>18s} {'5 restarts med/worst':>22s}")
for tol in (1e-6, 1e-4, 1e-3):
    one, five = [], []
    for X, Xc, bad, keep in masks:
        f, _ = refit(Xc, keep, tol)
        one.append(nr(X, f[0] @ f[1].T, bad))
        best, bo = None, np.inf
        for s in range(5):
            f2, _ = refit(Xc, keep, tol, seed=None if s == 0 else 7919 * s)
            o = np.linalg.norm((Xc - f2[0] @ f2[1].T)[keep])
            if o < bo: best, bo = f2, o
        five.append(nr(X, best[0] @ best[1].T, bad))
    print(f"{tol:8.0e} {np.median(one):8.4f}/{max(one):.4f} "
          f"{np.median(five):13.4f}/{max(five):.4f}")
print("   expected: restarts fix the worst case at 1e-6 and 1e-4, not at 1e-3\n")

print("(c) through the public API")
print(f"{'data':7s} {'kind':5s} {'restarts':>9s} {'median':>9s} {'worst':>9s}")
for sparse, kind in ((True, "scat"), (False, "col")):
    for n in (1, 5):
        es = []
        for rep in range(20):
            X, Xc, bad = case(rep, sparse, kind)
            m = EnAInem(n_components=3, robust=True, random_state=1000 + rep, n_restarts=n)
            r = m.fit_transform(Xc)
            es.append(nr(X, r["B"][0] @ r["B"][1].T, bad))
        print(f"{'sparse' if sparse else 'dense':7s} {kind:5s} {n:9d} "
              f"{np.median(es):9.4f} {max(es):9.4f}")
print("   expected sparse/scat: 0.0037/0.0795 at 1, 0.0036/0.0057 at 5")
