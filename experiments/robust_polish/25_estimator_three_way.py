"""Three-way data through the estimator: EnAInem(robust=True, holdout=True,
holdout_cut=0.05) on a tensor.

So asked, the estimator hides 10% of the entries, fits, checks the fit on the
hidden entries and refuses it above a relative error of 0.05 on two draws
(UnverifiedFitError), or when every refit runs away (DivergedFitError). An accepted fit is "good"
when its NRMSE on the honest entries is below 0.1.

  O  40 x 25 x 12, ranks 3 and 15, the design the cut was set on
  A  60 x 30 x 20, ranks 3 and 10, same generator
  B  25 x 40 x 15, ranks 4 and 8, gamma factors, 5% noise, outliers at 5x

Run:  python 25_estimator_three_way.py /path/to/repo O|A|B [replicates]
"""
from _harness import *
from enainem import UnverifiedFitError

CHECK = dict(holdout=True, holdout_cut=0.05)

DESIGNS = {
    "O": dict(dims=(40, 25, 12), ranks=(3, 15)),
    "A": dict(dims=(60, 30, 20), ranks=(3, 10), dist="exponential", zero_frac=0.70, noise=0.02, mag=12.0),
    "B": dict(dims=(25, 40, 15), ranks=(4, 8), dist="gamma", zero_frac=0.50, noise=0.05, mag=5.0),
}
which = sys.argv[2] if len(sys.argv) > 2 else "O"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
P = DESIGNS[which]


def make(rep, rank, sparse):
    if which == "O":
        return generate(rep, rank, sparse, P["dims"])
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
    if which == "O":
        return corrupt(X, rep, kind)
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


print(f"design {which}: {P}, {NREP} replicates")
print("cell                 fits | run-away  unverified | accepted: good poor  worst NRMSE | min caught")
tot = np.zeros(5, int)
for sparse in (False, True):
    sub = np.zeros(5, int)
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in P["ranks"]:
            ran, unv, good, poor, worst, caught = 0, 0, 0, 0, 0.0, []
            for rep in range(NREP):
                X = make(rep, rank, sparse)
                Xc, bad = spoil(X, rep, kind)
                m = EnAInem(n_components=rank, robust=True, random_state=20_000 + rep, **CHECK)
                try:
                    out = m.fit_transform(Xc)
                except DivergedFitError:
                    ran += 1
                    continue
                except UnverifiedFitError:
                    unv += 1
                    continue
                e = nrmse(X, m.generate_tensor(out["B"]), ~bad)
                good += e < 0.1
                poor += e >= 0.1
                worst = max(worst, e)
                if kind != "none":
                    caught.append((m.outliers_ & bad).sum() / bad.sum())
            sub += (NREP, ran, unv, good, poor)
            print(f"{'sparse' if sparse else 'dense ':6s} {kind:9s} r{rank:<2d} {NREP:5d} | {ran:8d} {unv:11d} | {good:14d} {poor:4d} {worst:12.4f} |"
                  + (f" {100 * min(caught):5.0f}%" if caught else "     -"), flush=True)
    print(f"{'sparse' if sparse else 'dense ':6s} total        {sub[0]:5d} | {sub[1]:8d} {sub[2]:11d} | {sub[3]:14d} {sub[4]:4d}")
    tot += sub
print(f"all                 {tot[0]:5d} | {tot[1]:8d} {tot[2]:11d} | {tot[3]:14d} {tot[4]:4d}")
