"""Why the threshold rule raises the threshold on arrays without outliers.

The level of a fiber of an array is the product of two loadings, so some
fibers of data without outliers lie wholly among its largest values, which
are the entries the first stage gives low weights to. The script measures
whether the rule then takes such fibers for contaminated lines.

1. The three-way arrays of scripts 15 and 16 (designs A and B, dense and
   sparse, two ranks, 10 replicates: 80 arrays), no outliers. One first
   stage per array; the rule is then applied to its weights from the
   starting thresholds 0.1 and 0.01. Per design and density:
     raised     arrays where the rule leaves the starting threshold
     masked     share of entries set aside at the starting threshold, median
     largest    share of those entries that are among the 10% largest
                values of the array, median
     uncovered  fibers masked at 90% or more, at the starting threshold and
                at the next threshold the rule tries (twice the start),
                median over the arrays
     of them    for the fibers uncovered at 0.2: share of their entries
                masked at 0.02, the next threshold from 0.01 (median over
                the dense arrays that have such fibers)

2. A matrix and an array with the same number of entries and of lines of 20
   entries, dense, same generator: 1800 x 20 and 60 x 30 x 20, ranks 3 and
   10, 20 replicates, no outliers. Per cell:
     raised     data sets where the rule leaves 0.1
     masked     share of entries set aside at 0.1, median
     largest    share of those entries that are among the 10% largest
                values of the data, median
     lines      data sets that have at least one line with 90% or more of
                its entries among the 8% largest values (counted on the
                data, without any fit)

Run:  python 21_rule_without_outliers.py /path/to/repo
"""
from _harness import *
import enainem._polish as P

DESIGNS = {
    "A": dict(dims=(60, 30, 20), ranks=(3, 10), dist="exponential", zero_frac=0.70, noise=0.02),
    "B": dict(dims=(25, 40, 15), ranks=(4, 8), dist="gamma", zero_frac=0.50, noise=0.05),
}


def make(D, rep, rank, sparse):
    """The array of scripts 15 and 16."""
    rng = np.random.default_rng(rep)
    factors = []
    for dim in D["dims"]:
        A = rng.exponential(size=(dim, rank)) if D["dist"] == "exponential" else rng.gamma(2.0, size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < D["zero_frac"]] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(size=empty.sum())
        factors.append(A)
    X = np.einsum("ir,jr,kr->ijk", *factors)
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + D["noise"] * X[support].mean() * rng.random(X.shape) * support, 0.0)


def first_stage_weights(X, rank, rep):
    n, zero = X.ndim, np.zeros(X.ndim)
    try:
        return P._fit_polished_coordinate_descent(X, [np.ones((d, rank)) for d in X.shape], [True] * n, zero, zero,
                                                  1e-6, 200, 20_000 + rep, 0, return_weights=True)[5]
    except DivergedFitError as error:
        return getattr(error, "D", None)


def lines(flag, dim):
    """Number of flagged entries per line running along `dim`."""
    return np.moveaxis(flag, dim, -1).reshape(-1, flag.shape[dim]).sum(axis=1)


def uncovered(keep):
    """Per mode, the lines masked at 90% or more (modes of 10 entries or more)."""
    out = []
    for dim in range(keep.ndim):
        n = keep.shape[dim]
        full = lines(~keep, dim) >= np.ceil(P._CONCENTRATED * n - 1e-9) if n >= P._MIN_FIBER else np.zeros(0, bool)
        out.append(full)
    return out


print("1. three-way arrays without outliers (designs A and B), 10 replicates per cell")
print("design data   start | raised    | masked largest | uncovered at start, at next")
total = {0.1: [0, 0, 0], 0.01: [0, 0, 0]}          # all, dense, sparse
of_them = []
for name, D in DESIGNS.items():
    for sparse in (False, True):
        rows = {0.1: [], 0.01: []}
        for rank in D["ranks"]:
            for rep in range(10):
                X = make(D, rep, rank, sparse)
                W = first_stage_weights(X, rank, rep)
                observed = np.ones(X.shape, bool)
                top = X >= np.quantile(X, 0.9)
                for start in (0.1, 0.01):
                    used = P._adaptive_mask(W, observed, rank, start)[1]
                    keep = P._mask_from_weights(W, observed, rank, start)
                    after = P._mask_from_weights(W, observed, rank, 2 * start)
                    rows[start].append((used > start, (~keep).mean(), (~keep & top).sum() / max((~keep).sum(), 1),
                                        sum(u.sum() for u in uncovered(keep)), sum(u.sum() for u in uncovered(after))))
                if not sparse:
                    at_02 = uncovered(P._mask_from_weights(W, observed, rank, 0.2))
                    low = ~P._mask_from_weights(W, observed, rank, 0.02)
                    n_masked = n_entries = 0
                    for dim, full in enumerate(at_02):
                        if full.any():
                            n_masked += lines(low, dim)[full].sum(); n_entries += full.sum() * X.shape[dim]
                    if n_entries:
                        of_them.append(n_masked / n_entries)
        for start in (0.1, 0.01):
            r = np.array(rows[start], float)
            total[start][0] += int(r[:, 0].sum()); total[start][2 if sparse else 1] += int(r[:, 0].sum())
            print(f"{name}      {'sparse' if sparse else 'dense ':6s} {start:<5g} | {int(r[:, 0].sum()):2d} of {len(r)}  | "
                  f"{100 * np.median(r[:, 1]):5.1f}%  {100 * np.median(r[:, 2]):5.1f}% | {np.median(r[:, 3]):4.1f}  {np.median(r[:, 4]):4.1f}", flush=True)
for start in (0.1, 0.01):
    t = total[start]
    print(f"from {start:g}: raised on {t[0]} of 80 arrays; dense {t[1]} of 40, sparse {t[2]} of 40")
print(f"fibers uncovered at 0.2 (dense arrays that have some: {len(of_them)} of 40): share of their entries masked at 0.02, "
      f"median {100 * np.median(of_them):.0f}%, smallest {100 * min(of_them):.0f}%, largest {100 * max(of_them):.0f}%")

print("\n2. a matrix and an array with the same entries and lines of 20 entries, dense, no outliers, 20 replicates")
print("data              rank | raised    | masked largest | lines")
for rank in (3, 10):
    for dims in ((1800, 20), (60, 30, 20)):
        raised = has_lines = 0
        masked, largest = [], []
        for rep in range(20):
            X = generate(rep, rank, False, dims=dims)
            W = first_stage_weights(X, rank, rep)
            observed = np.ones(X.shape, bool)
            raised += P._adaptive_mask(W, observed, rank, 0.1)[1] > 0.1
            out = ~P._mask_from_weights(W, observed, rank, 0.1)
            masked.append(out.mean()); largest.append((out & (X >= np.quantile(X, 0.9))).sum() / max(out.sum(), 1))
            has_lines += sum(u.sum() for u in uncovered(X < np.quantile(X, 0.92))) > 0
        print(f"{' x '.join(map(str, dims)):17s} {rank:4d} | {raised:2d} of 20  | {100 * np.median(masked):5.1f}%  {100 * np.median(largest):5.1f}% | {has_lines:2d} of 20", flush=True)
