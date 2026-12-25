"""An adaptive tau from mask stability. 25 Dec 2026.

From Paul's proposal (25 Dec) to raise tau automatically and stop on a
structural signal. Script 09 showed the dead-line signal alone cannot
terminate -- scattered corruption produces no dead line at ANY tau up to 0.30,
so "raise until a line dies" would ratchet forever. But 09 also showed
something usable: in every healthy cell the mask is IDENTICAL across the whole
tau ladder (40 entries, or 360, unchanged from 0.01 to 0.30), while the failing
cell moves 346 -> 360 and then settles.

So the candidate rule is stability, not death:

    raise tau while the mask keeps changing; stop once it settles.

This terminates at once where the detector already agrees with itself, and
takes one step where it does not.

The hard case is CLEAN data, included here. Table 3 showed trimming grows with
tau on clean data (145 -> 226 dense), so if the mask never settles there the
rule ratchets and over-trims -- which would kill it.

Everything is per-replicate. Script 09 aggregated with max and median and
nearly hid the effect.

Run:  python 10_mask_stability_rule.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
MAG, N_SCATTER, N_COLS = 12.0, 40, 3
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
SETTLE = 0.02          # mask counts as settled if it moves by <2% of itself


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
    if kind == "none":
        return X.copy(), bad
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    else:
        bad[:, rng.choice(COLS, N_COLS, replace=False)] = True
    Xc = X.copy(); Xc[bad] = X.max() * MAG
    return Xc, bad


def masks_over_tau(Xc, rep):
    out = []
    for tau in TAUS:
        m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                    random_state=20_000 + rep)
        m.fit_transform(Xc)
        out.append(m.outliers_.copy())
    return out


def settles_at(masks):
    """First tau whose mask is within SETTLE of the next one's. Index into TAUS."""
    for i in range(len(masks) - 1):
        a, b = masks[i].sum(), masks[i + 1].sum()
        moved = np.logical_xor(masks[i], masks[i + 1]).sum()
        ref = max(a, b, 1)
        if moved / ref <= SETTLE:
            return i
    return len(masks) - 1


print(f"Rule: raise tau while the mask moves by more than {SETTLE:.0%} of itself.")
print(f"Ladder: {TAUS}\n")
print(f"{'data':7s} {'corruption':11s} | {'picked tau (count over reps)':34s} | "
      f"{'blind@rule':>10s} {'blind@1e-2':>10s} {'trim@rule':>10s} {'trim@1e-2':>10s}")
for sparse in (False, True):
    for kind in ("none", "scattered", "column"):
        picked, blind_rule, blind_fixed, trim_rule, trim_fixed = [], 0, 0, [], []
        for rep in range(N_REP):
            X = generate(rep, 3, sparse)
            Xc, bad = corrupt(X, rep, kind)
            masks = masks_over_tau(Xc, rep)
            i = settles_at(masks)
            picked.append(TAUS[i])
            if kind == "none":
                trim_rule.append(int(masks[i].sum()))
                trim_fixed.append(int(masks[0].sum()))
            else:
                blind_rule += (masks[i] & bad).sum() == 0
                blind_fixed += (masks[0] & bad).sum() == 0
        tally = ", ".join(f"{t:g}x{picked.count(t)}" for t in TAUS if picked.count(t))
        name_d = 'sparse' if sparse else 'dense'
        tr = f"{int(np.median(trim_rule)):10d}" if trim_rule else f"{'-':>10s}"
        tf = f"{int(np.median(trim_fixed)):10d}" if trim_fixed else f"{'-':>10s}"
        br = f"{blind_rule:10d}" if kind != "none" else f"{'-':>10s}"
        bf = f"{blind_fixed:10d}" if kind != "none" else f"{'-':>10s}"
        print(f"{name_d:7s} {kind:11s} | {tally:34s} | {br} {bf} {tr} {tf}")
