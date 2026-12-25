"""Can dead lines tell us when to stop raising tau? 25 Dec 2026.

Paul's proposal, 25 Dec: raise tau automatically and use the dead-line zeroing
as the stopping signal. The intuition is structural rather than distributional,
which is why it is worth more than the gap rule of Section 6.3: column-aligned
corruption that is CORRECTLY caught empties whole lines, whereas scattered
corruption never does. So the appearance of a dead line may mark the moment the
detector starts seeing the structure.

For the rule to work it must do two things at once:
  (a) FIRE in the failing cell (sparse + column) at or before the tau that
      fixes detection -- tau = 2e-2, per Table 3;
  (b) STAY QUIET in the healthy cells, at least until well past their working
      tau, or it would ratchet them into needless over-trimming.

(b) is the hard half and the reason to measure rather than argue: at a high
enough tau ANY cell starts losing lines to over-trimming, and if that happens
near the same tau the signal carries no information.

Reports, per cell and per tau: ground-truth detection (for evaluation ONLY,
never available to a real rule), entries masked, dead rows, dead columns, and
whole columns fully masked.

Run:  python 09_dead_line_rule.py /path/to/enainem-repo
"""
import sys, warnings; warnings.filterwarnings("ignore")
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO)
import numpy as np
from enainem import EnAInem

N_REP, ROWS, COLS = 20, 120, 25
MAG, N_SCATTER, N_COLS = 12.0, 40, 3
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1, 2e-1, 3e-1]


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
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, N_SCATTER, replace=False)] = True
    else:
        bad[:, rng.choice(COLS, N_COLS, replace=False)] = True
    Xc = X.copy(); Xc[bad] = X.max() * MAG
    return Xc, bad


print("Ground truth ('caught', 'blind') is for EVALUATION ONLY -- a real rule")
print("sees only the right-hand columns.\n")
for sparse in (False, True):
    for kind in ("scattered", "column"):
        name = ('sparse' if sparse else 'dense') + "/" + kind
        print(f"--- {name} " + "-" * (58 - len(name)))
        print(f"{'tau':>7s} {'blind':>6s} {'mincaught':>10s} | "
              f"{'masked':>8s} {'deadrow':>8s} {'deadcol':>8s} {'fullcol':>8s}")
        for tau in TAUS:
            blind, caught, masked, drow, dcol, fcol = 0, [], [], [], [], []
            for rep in range(N_REP):
                X = generate(rep, 3, sparse)
                Xc, bad = corrupt(X, rep, kind)
                m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                            random_state=20_000 + rep)
                m.fit_transform(Xc)
                flagged = m.outliers_
                pct = 100.0 * (flagged & bad).sum() / bad.sum()
                caught.append(pct); blind += pct == 0.0
                keep = m.used_
                observed = ~np.isnan(Xc)
                masked.append(int(flagged.sum()))
                # a line is dead when none of its OBSERVED entries survive
                drow.append(int(((keep & observed).sum(axis=1) == 0).sum()))
                dcol.append(int(((keep & observed).sum(axis=0) == 0).sum()))
                fcol.append(int((flagged.sum(axis=0) == ROWS).sum()))
            print(f"{tau:7.2f} {blind:6d} {min(caught):9.0f}% | "
                  f"{int(np.median(masked)):8d} {max(drow):8d} {max(dcol):8d} "
                  f"{max(fcol):8d}")
        print()
