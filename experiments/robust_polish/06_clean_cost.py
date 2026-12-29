"""What the robust path costs on UNCONTAMINATED data (supplement, Table S2).

The original measurement behind Table 4 was made interactively and never
scripted; this reconstructs it. It reproduces identically against the 24 Dec
and 25 Dec packages, so the numbers here supersede the unscripted ones.

Three questions:
  (a) ordinary fast-HALS against the robust path, clean data, ranks 3 and 15;
  (b) is the cost about HOW MANY entries are dropped, or WHICH -- compared
      against masking the same count at random positions;
  (c) how much of it restarts recover.

Run:  python 06_clean_cost.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem, DivergedFitError

N_REP = 20


def generate(rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep)
    factors = []
    for dim in (120, 25):
        A = rng.exponential(size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = factors[0] @ factors[1].T
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[support].mean() * rng.random(X.shape) * support, 0.0)


def nrmse(X, rec, where=None):
    if rec is None:
        return np.nan
    sel = np.ones(X.shape, bool) if where is None else where
    return np.sqrt(((X[sel] - rec[sel]) ** 2).mean()) / X[sel].std()


def fit(X, rank, rep, **kw):
    m = EnAInem(n_components=rank, random_state=20_000 + rep, **kw)
    try:
        out = m.fit_transform(X)
    except DivergedFitError:            # refused: every refit ran away
        return m, None
    return m, out["B"][0] @ out["B"][1].T


print("(a) clean data: ordinary against robust    [median / worst over %d reps]" % N_REP)
print("    Worst matters: the robust refit can land in a bad basin on CLEAN data")
print("    and diverge. Restarts cure it; the default n_restarts=1 does not.")
print(f"{'data':7s} {'rank':>5s} {'ordinary':>17s} {'robust':>17s} {'trimmed':>9s}")
trim_record = {}
for sparse in (False, True):
    for rank in (3, 15):
        o, r, t = [], [], []
        for rep in range(N_REP):
            X = generate(rep, rank, sparse)
            _, rec_o = fit(X, rank, rep, robust=False)
            m_r, rec_r = fit(X, rank, rep, robust=True)
            o.append(nrmse(X, rec_o)); r.append(nrmse(X, rec_r))
            t.append(int(m_r.outliers_.sum()))
        trim_record[(sparse, rank)] = int(np.median(t))
        print(f"{'sparse' if sparse else 'dense':7s} {rank:5d} "
              f"{np.median(o):8.4f} /{max(o):8.4f} "
              f"{np.nanmedian(r):8.4f} /{np.nanmax(r):8.4f} {int(np.median(t)):9d}"
              f"   refused {int(np.isnan(r).sum())}")

print("\n(b) which entries, or how many? rank 15, same count masked at random")
print(f"{'data':7s} {'robust':>10s} {'random mask':>13s} {'count':>7s}")
for sparse in (False, True):
    rob, rnd = [], []
    count = trim_record[(sparse, 15)]
    for rep in range(N_REP):
        X = generate(rep, 15, sparse)
        _, rec_r = fit(X, 15, rep, robust=True)
        rob.append(nrmse(X, rec_r))
        rng = np.random.default_rng(777 + rep)
        Xm = X.astype(float).copy()
        flat = rng.choice(X.size, min(count, X.size - 1), replace=False)
        Xm.ravel()[flat] = np.nan
        _, rec_m = fit(Xm, 15, rep, robust=False, force_all_finite=False)
        rnd.append(nrmse(X, rec_m))
    print(f"{'sparse' if sparse else 'dense':7s} {np.nanmedian(rob):10.4f} "
          f"{np.nanmedian(rnd):13.4f} {count:7d}")

print("\n(c) how much restarts recover, rank 15, clean data")
print(f"{'data':7s} {'1 restart':>10s} {'5 restarts':>11s}")
for sparse in (False, True):
    one, five = [], []
    for rep in range(N_REP):
        X = generate(rep, 15, sparse)
        _, r1 = fit(X, 15, rep, robust=True, n_restarts=1)
        _, r5 = fit(X, 15, rep, robust=True, n_restarts=5)
        one.append(nrmse(X, r1)); five.append(nrmse(X, r5))
    print(f"{'sparse' if sparse else 'dense':7s} {np.nanmedian(one):10.4f} {np.nanmedian(five):11.4f}")
