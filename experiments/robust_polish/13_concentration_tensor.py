"""Does the concentration rule survive the three-way failure? 25 Dec 2026.

Paul's adaptive-tau proposal was motivated by the THREE-WAY failure of script
08 -- sparse 3-way data blind in 20 of 20 under both fiber and slice
corruption -- but scripts 09-12 only ever tested it on matrices. This closes
that gap.

Generalizing the predicate. In a matrix a corrupted column is simultaneously a
mode-0 fiber and a mode-1 slice, so "concentrated column" is unambiguous. In
three-way they part company. Counting concentrated FIBERS ALONG EVERY MODE
covers all three geometries and reduces to the matrix implementation at N=2:

    matrix column    = a mode-0 fiber
    3-way fiber      = a mode-2 fiber (X[i, j, :])
    3-way slice      = n_1 fully masked mode-0 fibers (X[:, j, k] for each j)

A specific risk this run has to settle: in the slice case, SUCCEEDING at
detection means masking a whole slice, which is precisely what produced the
all-NaN fit traced in compute-record/09_three_way_pilot.out. The rule may fix
the detection and trigger the defect. Non-finite fits are therefore counted
and reported separately rather than folded into the error.

Run with the ndim>2 guard lifted in a SANDBOX COPY:
    python 13_concentration_tensor.py /path/to/enainem-tensorpilot
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

DIMS = (40, 25, 12)
N_REP = 20
MAG = 12.0
N_SCATTER, N_FIBERS, N_SLICES = 160, 120, 1
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVY = 0.90                      # FROZEN at script 11's value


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
    return np.maximum(X + 0.02 * X[support].mean() * rng.random(X.shape) * support, 0.0)


def corrupt(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "none":
        return X.copy(), bad
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    elif kind == "fiber":
        flat = rng.choice(DIMS[0] * DIMS[1], N_FIBERS, replace=False)
        ii, jj = np.unravel_index(flat, (DIMS[0], DIMS[1]))
        bad[ii, jj, :] = True
    else:
        for k in rng.choice(DIMS[2], N_SLICES, replace=False):
            bad[:, :, k] = True
    Xc = X.copy(); Xc[bad] = X.max() * MAG
    return Xc, bad


def concentration(mask, observed):
    """Concentrated fibers, summed over every mode. N=2 gives script 11's count."""
    total = 0
    for d in range(mask.ndim):
        m = np.moveaxis(mask, d, -1).reshape(-1, mask.shape[d])
        o = np.moveaxis(observed, d, -1).reshape(-1, mask.shape[d])
        obs = o.sum(axis=1)
        hit = (m & o).sum(axis=1)
        frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
        total += int(((frac >= HEAVY) & (obs > 0)).sum())
    return total


print(f"three-way {DIMS[0]} x {DIMS[1]} x {DIMS[2]}, {N_REP} reps, HEAVY={HEAVY} FROZEN")
print("'nonfinite' counts replicates whose fit contained NaN or inf.\n")
print(f"{'data':7s} {'corruption':11s} | {'picked tau':22s} | {'blind':>5s} "
      f"{'(fixed)':>8s} | {'trim':>6s} {'(fixed)':>8s} | {'nonfin':>7s} {'(fixed)':>8s}")
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        picked, br, bf, tr, tf, nf_r, nf_f = [], 0, 0, [], [], 0, 0
        for rep in range(N_REP):
            X = generate(rep, 3, sparse)
            Xc, bad = corrupt(X, rep, kind)
            observed = ~np.isnan(Xc)
            masks, bad_fit = [], []
            for tau in TAUS:
                m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                            random_state=20_000 + rep)
                out = m.fit_transform(Xc)
                masks.append(m.outliers_.copy())
                bad_fit.append(not all(np.isfinite(b).all() for b in out["B"]))
            i, c_prev = 0, concentration(masks[0], observed)
            for j in range(1, len(masks)):
                c = concentration(masks[j], observed)
                if c > c_prev:
                    i, c_prev = j, c
                else:
                    break
            picked.append(TAUS[i])
            nf_r += bad_fit[i]; nf_f += bad_fit[0]
            if kind == "none":
                tr.append(int(masks[i].sum())); tf.append(int(masks[0].sum()))
            else:
                br += (masks[i] & bad).sum() == 0
                bf += (masks[0] & bad).sum() == 0
        tally = ", ".join(f"{t:g}x{picked.count(t)}" for t in TAUS if picked.count(t))
        nd = 'sparse' if sparse else 'dense'
        b1 = f"{br:5d} {bf:8d}" if kind != "none" else f"{'-':>5s} {'-':>8s}"
        t1 = (f"{int(np.median(tr)):6d} {int(np.median(tf)):8d}" if tr
              else f"{'-':>6s} {'-':>8s}")
        print(f"{nd:7s} {kind:11s} | {tally:22s} | {b1} | {t1} | {nf_r:7d} {nf_f:8d}")
