"""Hold out the concentration rule. 25 Dec 2026.

Script 11's rule passes on the design it was built against: 0 blind
everywhere, clean data trimmed at exactly its tau = 1e-2 values, and tau
raised in 8 of 20 sparse/column replicates -- precisely the 8 that were blind.

That is not yet evidence. HEAVY = 0.90 was chosen on that design, after two
earlier rules had failed on it, which is the loop that produced the gap rule
of Section 6.3: it passed on its own grid and then caught nothing at 3x
magnitude, nothing at 30% corruption, and nothing on PMC.

So this runs the rule on conditions it has never seen, with HEAVY and the
ladder FROZEN at script 11's values:

  magnitude   3x, 6x, 20x   (built at 12x)
  rate        6 of 25 columns, 24%   (built at 3 of 25, 12%)
  rank        15   (built at 3)

The rule must still give 0 blind AND leave clean data at its tau = 1e-2
trimming. A rule that only works at the magnitude it was tuned on is the gap
rule again.

Also reports the WORST clean-data NRMSE, because script 11 showed 33.74 on
dense clean data at rank 3 where Table 4's median is 0.0074 -- a tail the
median hides.

Run:  python 12_concentration_holdout.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVY = 0.90                 # FROZEN at script 11's value
N_SCATTER = 40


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


def concentration(mask, observed):
    obs = observed.sum(axis=0)
    hit = (mask & observed).sum(axis=0)
    frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
    return int((frac >= HEAVY).sum())


def run_cell(sparse, kind, mag, n_cols, rank):
    picked, blind_rule, blind_fixed, trim_rule, trim_fixed, errs = [], 0, 0, [], [], []
    for rep in range(N_REP):
        X = generate(rep, rank, sparse)
        Xc, bad = corrupt(X, rep, kind, mag, n_cols)
        observed = ~np.isnan(Xc)
        masks, fits = [], []
        for tau in TAUS:
            m = EnAInem(n_components=rank, robust=True, adaptive_tau=False, target_polish_tau=tau,
                        random_state=20_000 + rep)
            out = m.fit_transform(Xc)
            masks.append(m.outliers_.copy())
            fits.append(out["B"][0] @ out["B"][1].T)
        i, c_prev = 0, concentration(masks[0], observed)
        for j in range(1, len(masks)):
            c = concentration(masks[j], observed)
            if c > c_prev:
                i, c_prev = j, c
            else:
                break
        picked.append(TAUS[i])
        if kind == "none":
            trim_rule.append(int(masks[i].sum())); trim_fixed.append(int(masks[0].sum()))
            errs.append(np.sqrt(((X - fits[i]) ** 2).mean()) / X.std())
        else:
            blind_rule += (masks[i] & bad).sum() == 0
            blind_fixed += (masks[0] & bad).sum() == 0
            h = ~bad
            errs.append(np.sqrt(((X[h] - fits[i][h]) ** 2).mean()) / X[h].std())
    return picked, blind_rule, blind_fixed, trim_rule, trim_fixed, errs


def report(label, sparse, kind, mag, n_cols, rank):
    picked, br, bf, tr, tf, errs = run_cell(sparse, kind, mag, n_cols, rank)
    tally = ", ".join(f"{t:g}x{picked.count(t)}" for t in TAUS if picked.count(t))
    b = f"{br:5d} {bf:7d}" if kind != "none" else f"{'-':>5s} {'-':>7s}"
    t = (f"{int(np.median(tr)):6d} {int(np.median(tf)):7d}" if tr
         else f"{'-':>6s} {'-':>7s}")
    print(f"{label:28s} | {tally:22s} | {b} | {t} | {max(errs):10.4f}")


print(f"HEAVY = {HEAVY} and the ladder are FROZEN at script 11's values.\n")
hdr = (f"{'held-out condition':28s} | {'picked tau':22s} | "
       f"{'blind':>5s} {'(fixed)':>7s} | {'trim':>6s} {'(fixed)':>7s} | {'worstNRMSE':>10s}")
print(hdr); print("-" * len(hdr))

print("MAGNITUDE (built at 12x)")
for mag in (3.0, 6.0, 20.0):
    for sparse in (False, True):
        report(f"  {'sparse' if sparse else 'dense'}/column {mag:g}x",
               sparse, "column", mag, 3, 3)

print("\nRATE (built at 3 of 25 columns)")
for sparse in (False, True):
    report(f"  {'sparse' if sparse else 'dense'}/column 6 of 25",
           sparse, "column", 12.0, 6, 3)

print("\nRANK (built at rank 3)")
for sparse in (False, True):
    report(f"  {'sparse' if sparse else 'dense'}/column rank 15",
           sparse, "column", 12.0, 3, 15)
for sparse in (False, True):
    report(f"  {'sparse' if sparse else 'dense'}/clean rank 15",
           sparse, "none", 12.0, 3, 15)

print("\nCLEAN TAIL (built and reported at rank 3)")
for sparse in (False, True):
    report(f"  {'sparse' if sparse else 'dense'}/clean rank 3",
           sparse, "none", 12.0, 3, 3)
