"""Adaptive tau from mask CONCENTRATION. 25 Dec 2026.

Two halves of Paul's 25 Dec proposal, each of which fails alone:

  dead lines (script 09)  -- informative when it fires, but scattered
      corruption produces no dead line at ANY tau on the ladder, so a rule that
      ratchets until a line dies never terminates on half the design.
  mask stability (script 10) -- fixes the failing cell outright (8 blind -> 0,
      raising tau only in the 10 replicates that need it) but never settles on
      CLEAN data, ratcheting to the top of the ladder and over-trimming by
      ~56%. A fixed tau = 2e-2 then dominates it.

The diagnosis is that stability cannot distinguish two reasons a mask grows:
on clean data it grows because tau simply trims more, with the extra entries
scattered; in the failing cell it grows because the detector is locating
STRUCTURE, and the extra entries complete whole columns.

So the criterion is neither change nor death, but whether the change is
CONCENTRATING:

    raise tau only while the number of heavily-masked columns strictly
    increases; stop as soon as a raise buys no new concentration.

Predicted behaviour, to be confirmed or refuted below:
    clean            concentration 0 -> 0, stop at once, no over-trimming
    scattered        mask frozen, concentration 0, stop at once
    dense/column     concentration already 3 at 1e-2, no increase, stop at once
    sparse/column    concentration rises as columns complete, raise once

Run:  python 11_concentration_rule.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
MAG, N_SCATTER, N_COLS = 12.0, 40, 3
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVY = 0.90        # a column counts as concentrated at >=90% masked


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


def concentration(mask, observed):
    """How many columns are at least HEAVY-masked, among their observed entries."""
    obs = observed.sum(axis=0)
    hit = (mask & observed).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
    return int((frac >= HEAVY).sum())


print(f"Rule: raise tau only while the count of >={HEAVY:.0%}-masked columns rises.")
print(f"Ladder: {TAUS}\n")
print(f"{'data':7s} {'corruption':11s} | {'picked tau':26s} | "
      f"{'blind':>6s} {'(fixed)':>8s} {'trim':>7s} {'(fixed)':>8s} {'worstNRMSE':>11s}")
for sparse in (False, True):
    for kind in ("none", "scattered", "column"):
        picked, blind_rule, blind_fixed, trim_rule, trim_fixed, errs = [], 0, 0, [], [], []
        for rep in range(N_REP):
            X = generate(rep, 3, sparse)
            Xc, bad = corrupt(X, rep, kind)
            observed = ~np.isnan(Xc)
            masks, fits = [], []
            for tau in TAUS:
                m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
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
                trim_rule.append(int(masks[i].sum()))
                trim_fixed.append(int(masks[0].sum()))
                errs.append(np.sqrt(((X - fits[i]) ** 2).mean()) / X.std())
            else:
                blind_rule += (masks[i] & bad).sum() == 0
                blind_fixed += (masks[0] & bad).sum() == 0
                honest = ~bad
                errs.append(np.sqrt(((X[honest] - fits[i][honest]) ** 2).mean())
                            / X[honest].std())
        tally = ", ".join(f"{t:g}x{picked.count(t)}" for t in TAUS if picked.count(t))
        nd = 'sparse' if sparse else 'dense'
        tr = f"{int(np.median(trim_rule)):7d}" if trim_rule else f"{'-':>7s}"
        tf = f"{int(np.median(trim_fixed)):8d}" if trim_fixed else f"{'-':>8s}"
        br = f"{blind_rule:6d}" if kind != "none" else f"{'-':>6s}"
        bf = f"{blind_fixed:8d}" if kind != "none" else f"{'-':>8s}"
        print(f"{nd:7s} {kind:11s} | {tally:26s} | {br} {bf} {tr} {tf} {max(errs):11.4f}")
