"""The threshold rule on two designs it was not set on.

The constants of the rule (0.90, 10 entries, 0.01, the ladder) were set on the
120 x 25 matrix design, with the 40 x 25 x 12 arrays in view. Designs A and B
of 24_holdout_other_designs.py were chosen afterwards, and the rule was not
changed after they were run:

  A  60 x 30 x 20, ranks 3 and 10, same generator
  B  25 x 40 x 15, ranks 4 and 8, gamma(2) factors, half of the factor
     entries zeroed in the sparse case, 5% noise, outliers at 5 times the
     clean maximum

The robust fit runs on the whole array, without hold-out, at the fixed
threshold and with the rule. Per cell: replicates that detect nothing
("blind"), the smallest share of planted entries detected, the largest number
of honest entries flagged, the thresholds reached, and the number of
replicates in which the rule left its first rung.

Run:  python 30_rule_on_later_designs.py /path/to/repo A|B [replicates]
"""
from _harness import *
from enainem._polish import _fit_polished_coordinate_descent

DESIGNS = {
    "A": dict(dims=(60, 30, 20), ranks=(3, 10), dist="exponential", zero_frac=0.70, noise=0.02, mag=12.0),
    "B": dict(dims=(25, 40, 15), ranks=(4, 8), dist="gamma", zero_frac=0.50, noise=0.05, mag=5.0),
}
which = sys.argv[2] if len(sys.argv) > 2 else "A"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
P = DESIGNS[which]
Z = np.zeros(3)
START = 0.01        # the default first rung for an array of three modes


def make(rep, rank, sparse):
    rng = np.random.default_rng(rep)
    factors = []
    for dim in P["dims"]:
        A = rng.exponential(size=(dim, rank)) if P["dist"] == "exponential" else rng.gamma(2.0, size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < P["zero_frac"]] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = np.einsum("ir,jr,kr->ijk", *factors)
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + P["noise"] * X[support].mean() * rng.random(X.shape) * support, 0.0)


def spoil(X, rep, kind):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    if kind == "scattered":
        bad.ravel()[rng.choice(X.size, int(round(0.013 * X.size)), replace=False)] = True
    elif kind == "fiber":
        n_pairs = X.shape[0] * X.shape[1]
        ii, jj = np.unravel_index(rng.choice(n_pairs, int(round(0.12 * n_pairs)), replace=False), X.shape[:2])
        bad[ii, jj, :] = True
    elif kind == "slice":
        bad[:, :, rng.integers(X.shape[2])] = True
    Xc = X.copy()
    Xc[bad] = X.max() * P["mag"]
    return Xc, bad


def detect(Xc, rank, rep, adaptive):
    info = {}
    try:
        keep = _fit_polished_coordinate_descent(
            Xc, [np.ones((n, rank)) for n in P["dims"]], [True] * 3, Z, Z, 1e-6, 200, 20_000 + rep, 0,
            adaptive_tau=adaptive, return_mask=True, info=info)[4]
    except DivergedFitError as error:        # the mask stands without the refit
        keep = error.keep
    return keep, info["tau"]


print(f"design {which}: {P}, {NREP} replicates")
print("cell                  | fixed: blind  min caught  max honest flagged | rule: blind  min caught  max honest flagged  thresholds reached")
moved_clean = 0
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in P["ranks"]:
            out = {}
            for adaptive in (False, True):
                caught, false, taus = [], [], []
                for rep in range(NREP):
                    X = make(rep, rank, sparse)
                    Xc, bad = spoil(X, rep, kind)
                    keep, tau = detect(Xc, rank, rep, adaptive)
                    if kind != "none":
                        caught.append((~keep & bad).sum() / bad.sum())
                    false.append(int((~keep & ~bad).sum()))
                    taus.append(round(float(tau), 4))
                out[adaptive] = (caught, false, taus)
            if kind == "none":
                moved_clean += sum(tau > START for tau in out[True][2])
            cell = f"{'sparse' if sparse else 'dense ':6s} {kind:9s} r{rank:<2d}"
            parts = []
            for adaptive in (False, True):
                caught, false, taus = out[adaptive]
                if caught:
                    parts.append(f"{sum(c == 0 for c in caught):5d} {100 * min(caught):9.0f}% {max(false):12d}")
                else:
                    parts.append(f"{'-':>5s} {'-':>10s} {max(false):12d}")
            print(f"{cell}   | {parts[0]}         | {parts[1]}       {sorted(set(out[True][2]))}; moved in {sum(tau > START for tau in out[True][2])}", flush=True)
print(f"fits without outliers where the rule left its first rung: {moved_clean} of {4 * NREP}")
