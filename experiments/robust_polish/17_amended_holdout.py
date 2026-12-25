"""Hold out the AMENDED concentration rule. 25 Dec 2026.

Script 16's amended rule -- raise tau while concentration rises OR the mask is
empty -- gives 0 blind in every cell tried, matrix and three-way, with no
clean-data cost. That is the point to be most careful, not least: the
amendment was derived from script 15's observation on the same data.

Held out here, with HEAVY=0.90 and the ladder FROZEN:
  magnitude  3x, 6x, 20x        (built at 12x)
  rank       15                 (built at 3)
  PMC with 200 planted outliers at 3x -- the test that killed the gap rule of
             Section 6.3 outright, where it caught 0 of 200 and the fixed
             threshold caught all 200.

Run:  python 17_amended_holdout.py /path/to/enainem-repo /path/to/pmc_dir
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1]
PMC = sys.argv[2] if len(sys.argv) > 2 else None
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVY = 0.90


def concentration(mask, observed, heavy=HEAVY):
    total = 0
    for d in range(mask.ndim):
        m = np.moveaxis(mask, d, -1).reshape(-1, mask.shape[d])
        o = np.moveaxis(observed, d, -1).reshape(-1, mask.shape[d])
        obs = o.sum(axis=1); hit = (m & o).sum(axis=1)
        frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
        total += int(((frac >= heavy) & (obs > 0)).sum())
    return total


def pick(masks, observed):
    i, c_prev = 0, concentration(masks[0], observed)
    for j in range(1, len(masks)):
        c = concentration(masks[j], observed)
        if c > c_prev or masks[i].sum() == 0:
            i, c_prev = j, c
        else:
            break
    return i


def generate(rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep); F = []
    for d in (ROWS, COLS):
        A = rng.exponential(size=(d, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            e = A.sum(1) == 0
            A[e, rng.integers(rank, size=e.sum())] = rng.exponential(size=e.sum())
        F.append(A)
    X = F[0] @ F[1].T
    sup = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[sup].mean() * rng.random(X.shape) * sup, 0.0)


def masks_for(Xc, rank, rep):
    out = []
    for tau in TAUS:
        m = EnAInem(n_components=rank, robust=True, adaptive_tau=False, target_polish_tau=tau,
                    random_state=20_000 + rep)
        m.fit_transform(Xc)
        out.append(m.outliers_.copy())
    return out


print(f"HEAVY={HEAVY} and the ladder FROZEN. blind counts out of {N_REP}.\n")
print(f"{'held-out condition':30s} | {'fixed':>6s} {'amended':>8s}")
print("-" * 50)
for mag in (3.0, 6.0, 20.0):
    for sparse in (True,):
        bf = ba = 0
        for rep in range(N_REP):
            X = generate(rep, 3, sparse)
            rng = np.random.default_rng(10_000 + rep)
            bad = np.zeros(X.shape, bool)
            bad[:, rng.choice(COLS, 3, replace=False)] = True
            Xc = X.copy(); Xc[bad] = X.max() * mag
            ms = masks_for(Xc, 3, rep)
            bf += (ms[0] & bad).sum() == 0
            ba += (ms[pick(ms, ~np.isnan(Xc))] & bad).sum() == 0
        print(f"{'sparse/column ' + f'{mag:g}x':30s} | {bf:6d} {ba:8d}")

for sparse in (False, True):
    bf = ba = 0
    for rep in range(N_REP):
        X = generate(rep, 15, sparse)
        rng = np.random.default_rng(10_000 + rep)
        bad = np.zeros(X.shape, bool)
        bad[:, rng.choice(COLS, 3, replace=False)] = True
        Xc = X.copy(); Xc[bad] = X.max() * 12.0
        ms = masks_for(Xc, 15, rep)
        bf += (ms[0] & bad).sum() == 0
        ba += (ms[pick(ms, ~np.isnan(Xc))] & bad).sum() == 0
    print(f"{('sparse' if sparse else 'dense') + '/column rank 15':30s} | {bf:6d} {ba:8d}")

for sparse in (False, True):
    tf, ta = [], []
    for rep in range(N_REP):
        X = generate(rep, 3, sparse)
        ms = masks_for(X, 3, rep)
        tf.append(int(ms[0].sum())); ta.append(int(ms[pick(ms, ~np.isnan(X))].sum()))
    print(f"{('sparse' if sparse else 'dense') + '/clean (trimmed)':30s} | "
          f"{int(np.median(tf)):6d} {int(np.median(ta)):8d}")

if PMC:
    print("\nPMC, 4893 x 111, rank 10, 200 planted outliers at 3x")
    C = np.hstack([np.load(f"{PMC}/pmc_male.npy"), np.load(f"{PMC}/pmc_female.npy")])
    nz = np.flatnonzero(C > 0)
    rng = np.random.default_rng(99)
    hit = rng.choice(nz, 200, replace=False)
    Cc = C.copy(); Cc.ravel()[hit] = C.max() * 3.0
    planted = np.zeros(C.shape, bool); planted.ravel()[hit] = True
    ms = masks_for(Cc, 10, 0)
    i = pick(ms, ~np.isnan(Cc))
    for name, idx in (("fixed tau=1e-2", 0), (f"amended (tau={TAUS[i]:g})", i)):
        caught = int((ms[idx] & planted).sum())
        false_pos = int((ms[idx] & ~planted).sum())
        print(f"  {name:22s}  caught {caught:3d}/200   other entries masked "
              f"{false_pos:5d} ({100*false_pos/int((C>0).sum()):.2f}% of nonzero)")
