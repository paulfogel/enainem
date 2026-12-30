"""Time and error of three fits on data WITHOUT outliers: the ordinary fit,
the robust fit, and a weighted fit by multiplicative updates.

The weighted fit minimizes the CIM-weighted loss, sum G (X - model)^2 with
G = exp(-E^2 / mean E^2), by multiplicative updates, for any number of modes.
It was written for this comparison, starts at random and is not tuned; its
stopping rule is that of the weighted fit of script 17.

Data: the 120 x 25 matrices of script 06 (true rank 3, fitted at 3 and 15),
the three-way arrays of designs 1 and 2 of script 12 without corruption, and,
the uncorrupted ORL images at 40 components (the reduced images stored in
orl_37x30.npz; see script 17).

With the argument "check", the script times instead the robust fit alone and
the robust fit with a tenth of the entries held out (holdout=True, no cut, so
one draw and no refusal), on the same data. With a cut, a fit refused on the
first draw is run a second time on another draw.

Run:  python 19_time_without_outliers.py /path/to/repo [check]
"""
import os, sys, time, warnings
sys.path.insert(0, sys.argv[1] + "/experiments/robust_polish")
from _harness import *
from enainem import EnAInem, DivergedFitError
warnings.filterwarnings("ignore")
EPS = np.finfo(np.float32).eps


def weighted_cim(X, rank, seed, max_iter=2000, tol=1e-6, every=10):
    rng = np.random.RandomState(seed); N = X.ndim
    scale = (X.mean() / rank) ** (1.0 / N)
    B = [scale * rng.random_sample((n, rank)) for n in X.shape]
    letters = "ijkl"[:N]
    full = ",".join(l + "r" for l in letters) + "->" + letters
    previous = None
    for iteration in range(max_iter):
        E2 = np.square(X - np.einsum(full, *B))
        G = np.exp(-E2 / max(E2.mean(), EPS))
        if iteration % every == 0:
            loss = float((G * E2).sum())
            if previous is not None and abs(previous - loss) <= tol * previous:
                break
            previous = loss
        GX = G * X
        for d in range(N):
            others = [B[i] for i in range(N) if i != d]
            sub = letters + "," + ",".join(letters[i] + "r" for i in range(N) if i != d) + "->" + letters[d] + "r"
            B[d] *= (np.einsum(sub, GX, *others, optimize=True)
                     / np.maximum(np.einsum(sub, G * np.einsum(full, *B), *others, optimize=True), EPS))
    return np.einsum(full, *B)


def model(out):
    B = out["B"]
    return B[0] @ B[1].T if len(B) == 2 else np.einsum("ir,jr,kr->ijk", *B)


def relative(X, R):
    return np.linalg.norm(X - R) / np.linalg.norm(X)


def three(X, rank, seed, **kw):
    result = []
    start = time.perf_counter()
    R = model(EnAInem(n_components=rank, random_state=seed, **kw).fit_transform(X))
    result.append((time.perf_counter() - start, relative(X, R)))
    start = time.perf_counter()
    try:
        error = relative(X, model(EnAInem(n_components=rank, random_state=seed, robust=True, **kw).fit_transform(X)))
    except DivergedFitError:
        error = np.nan
    result.append((time.perf_counter() - start, error))
    start = time.perf_counter()
    R = weighted_cim(X, rank, seed)
    result.append((time.perf_counter() - start, relative(X, R)))
    return result


def row(label, runs):
    t = [np.median([r[i][0] for r in runs]) for i in range(3)]
    e = [np.nanmedian([r[i][1] for r in runs]) for i in range(3)]
    refused = sum(np.isnan(r[1][1]) for r in runs)
    print(f"{label:32s} {len(runs):4d} | {t[0]:8.3f} {t[1]:8.3f} {t[2]:8.3f} | {t[1]/t[0]:7.1f} {t[2]/t[0]:7.1f} {t[2]/t[1]:7.1f} |"
          f" {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} | {refused}", flush=True)


CHECK = len(sys.argv) > 2 and sys.argv[2] == "check"


def two(X, rank, seed, **kw):
    """Robust fit without and with the check on held-out entries: (time, error) each."""
    result = []
    for extra in ({}, {"holdout": True}):
        start = time.perf_counter()
        try:
            error = relative(X, model(EnAInem(n_components=rank, random_state=seed, robust=True, **kw, **extra).fit_transform(X)))
        except DivergedFitError:
            error = np.nan
        result.append((time.perf_counter() - start, error))
    return result


def row_check(label, runs):
    t = [np.median([r[i][0] for r in runs]) for i in range(2)]
    e = [np.nanmedian([r[i][1] for r in runs]) for i in range(2)]
    refused = [sum(np.isnan(r[i][1]) for r in runs) for i in range(2)]
    print(f"{label:32s} {len(runs):4d} | {t[0]:8.3f} {t[1]:8.3f} | {t[1]/t[0]:7.1f} | {e[0]:.4f} {e[1]:.4f} | {refused[0]} {refused[1]}", flush=True)


fit, show = (two, row_check) if CHECK else (three, row)
if CHECK:
    print("median time in seconds and median relative error ||X - model|| / ||X||; robust fit without and with the check (one draw, no cut)")
    print(f"{'data without outliers':32s} {'fits':>4s} | {'rob':>8s} {'check':>8s} | {'ratio':>7s} | {'rob':>6s} {'check':>6s} | refused")
else:
    print("median time in seconds and median relative error ||X - model|| / ||X||; fits: ordinary, robust, weighted")
    print(f"{'data without outliers':32s} {'fits':>4s} | {'ord':>8s} {'rob':>8s} {'wgt':>8s} | {'rob/ord':>7s} {'wgt/ord':>7s} {'wgt/rob':>7s} |"
          f" {'ord':>6s} {'rob':>6s} {'wgt':>6s} | robust refused")
for sparse in (False, True):
    for rank in (3, 15):
        show(f"matrix 120x25 {'sparse' if sparse else 'dense'}, fitted rank {rank}",
             [fit(generate(rep, 3, sparse), rank, 20_000 + rep) for rep in range(10)])
for dims, ranks in (((40, 25, 12), (3, 15)), ((60, 30, 20), (3, 10))):
    for sparse in (False, True):
        for rank in ranks:
            show(f"array {'x'.join(map(str, dims))} {'sparse' if sparse else 'dense'}, rank {rank}",
                 [fit(generate(rep, rank, sparse, dims), rank, 20_000 + rep) for rep in range(5)])
X = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "orl_37x30.npz"))["images"].astype(float)
show("ORL images 1110x400, 40 components",
     [fit(X, 40, seed, tol=1e-4, max_iter=200, init="nndsvda") for seed in range(3)])
