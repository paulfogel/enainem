"""Three-way arrays without outliers: the ordinary fit against robust=True.

What does asking for robustness cost when there is nothing to be robust to?
Each array is fitted twice through the estimator, EnAInem(n_components) and
EnAInem(n_components, robust=True, holdout=True, holdout_cut=0.05). The
generating factors are known, so
both fits are scored against them as well as against each other.

  O  40 x 25 x 12, ranks 3 and 15
  A  60 x 30 x 20, ranks 3 and 10, same generator
  B  25 x 40 x 15, ranks 4 and 8, gamma factors, 5% noise

Per cell, over the replicates:
  refused     robust fits refused (run-away, failed check)
  trimmed     median number of entries the detector set aside
  NRMSE       median / worst, ordinary and robust
  truth       smallest similarity of a generating component to its match in
              the fit, median / worst over replicates, ordinary and robust
  agree       the same between the two fits, median / worst
  closer / same / worse
              accepted robust fits whose "truth" is above, within 0.05 of,
              or below that of the ordinary fit of the same array
  ord. poor   ordinary fits with a "truth" below 0.9; in brackets, how many
              of those arrays the robust fit recovered (truth 0.9 or more)
  random      ordinary fits from a random start (init="random") with a
              "truth" below 0.9; the default start is NNDSVD

Similarity of two components: product over the modes of the cosines of their
loadings; components are paired by the Hungarian method.

Run:  python 16_clean_arrays.py /path/to/repo O|A|B [replicates]
"""
from _harness import *
from enainem import UnverifiedFitError

CHECK = dict(holdout=True, holdout_cut=0.05)      # the check of script 12
from scipy.optimize import linear_sum_assignment

DESIGNS = {
    "O": dict(dims=(40, 25, 12), ranks=(3, 15), dist="exponential", zero_frac=0.70, noise=0.02),
    "A": dict(dims=(60, 30, 20), ranks=(3, 10), dist="exponential", zero_frac=0.70, noise=0.02),
    "B": dict(dims=(25, 40, 15), ranks=(4, 8), dist="gamma", zero_frac=0.50, noise=0.05),
}
which = sys.argv[2] if len(sys.argv) > 2 else "O"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 20
P = DESIGNS[which]


def make(rep, rank, sparse):
    """The array of scripts 12 and 15, and the factors that generate it."""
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
    return np.maximum(X + P["noise"] * X[support].mean() * rng.random(X.shape) * support, 0.0), factors


def weakest_match(F, G):
    """Smallest similarity of a component of F to its partner in G."""
    S = np.ones((F[0].shape[1], G[0].shape[1]))
    for a, b in zip(F, G):
        a = a / np.maximum(np.linalg.norm(a, axis=0), 1e-300)
        b = b / np.maximum(np.linalg.norm(b, axis=0), 1e-300)
        S *= a.T @ b
    rows, cols = linear_sum_assignment(-S)
    return float(S[rows, cols].min())


pair = lambda v: f"{np.median(v):.3f} / {max(v):.3f}" if len(v) else "      -      "
low = lambda v: f"{np.median(v):.2f} / {min(v):.2f}" if len(v) else "     -     "
print(f"design {which}: {P}, {NREP} replicates, no outliers")
print("cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random")
total = dict(fits=0, refused=0, closer=0, same=0, worse=0, accepted=0, poor=0, rescued=0)
for sparse in (False, True):
    for rank in P["ranks"]:
        e0, e1, t0, t1, agree, trimmed, refused = [], [], [], [], [], [], []
        closer = same = worse = rescued = poor_random = 0
        for rep in range(NREP):
            X, truth = make(rep, rank, sparse)
            everything = np.ones(X.shape, bool)
            plain = EnAInem(n_components=rank, random_state=20_000 + rep).fit_transform(X)["B"]
            e0.append(nrmse(X, recon(plain), everything)); t0.append(weakest_match(truth, plain))
            other = EnAInem(n_components=rank, init="random", random_state=20_000 + rep).fit_transform(X)["B"]
            poor_random += weakest_match(truth, other) < 0.9
            model = EnAInem(n_components=rank, robust=True, random_state=20_000 + rep, **CHECK)
            try:
                robust = model.fit_transform(X)["B"]
            except (DivergedFitError, UnverifiedFitError) as error:
                refused.append(type(error).__name__)
                if hasattr(model, "used_"):
                    trimmed.append(int((~model.used_).sum()))
                continue
            trimmed.append(int((~model.used_).sum()))
            e1.append(nrmse(X, recon(robust), everything)); t1.append(weakest_match(truth, robust))
            agree.append(weakest_match(plain, robust)); gap = t1[-1] - t0[rep]
            closer += gap > 0.05; worse += gap < -0.05; same += abs(gap) <= 0.05
            rescued += t0[rep] < 0.9 and t1[-1] >= 0.9
        poor = sum(v < 0.9 for v in t0)
        for key, value in (("fits", NREP), ("refused", len(refused)), ("closer", closer), ("same", same),
                           ("worse", worse), ("accepted", len(e1)), ("poor", poor), ("rescued", rescued)):
            total[key] += value
        why = f"{sum(r == 'DivergedFitError' for r in refused)}+{sum(r == 'UnverifiedFitError' for r in refused)}"
        print(f"{'sparse' if sparse else 'dense ':6s} r{rank:<2d}   | {why:>7s} {int(np.median(trimmed)) if trimmed else 0:8d} | "
              f"{pair(e0)}  {pair(e1)} |   {low(t0)}    {low(t1)}  | {low(agree)}  | {closer:5d} {same:5d} {worse:5d} | {poor} ({rescued})     | {poor_random}", flush=True)
print(f"refused {total['refused']} of {total['fits']} (run-away + failed check); of {total['accepted']} accepted: "
      f"closer {total['closer']}, same {total['same']}, worse {total['worse']}; "
      f"ordinary fit poor in {total['poor']}, of which the robust fit recovered {total['rescued']}")
