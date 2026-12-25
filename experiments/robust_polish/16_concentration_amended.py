"""The concentration rule, amended for an empty mask. 25 Dec 2026.

Script 13 found the rule does nothing for three-way sparse structured
corruption (20 -> 20 on fibers, 20 -> 19 on slices). Script 15 found why: at
tau = 0.01 and 0.03 the detector flags LITERALLY NOTHING there -- trim is 0 --
so concentration is identically zero and cannot rise. The signal was not
wrong; there was no mask to measure. Script 15 also found tau = 0.10 fixes
that case outright (20 -> 0 on both geometries).

Amendment, one clause:

    raise tau while the concentration rises OR THE MASK IS EMPTY.

An empty mask means nothing has been found, so raising costs nothing. On
matrices the mask is never empty -- clean trims 145/65, scattered 40, column
346+ -- so this should leave every matrix result untouched. Both are checked
below rather than assumed.

Run:  python 16_concentration_amended.py <matrix-repo> <tensor-pilot-repo>
"""
import sys, warnings; warnings.filterwarnings("ignore")
MREPO, TREPO = sys.argv[1], sys.argv[2]
import numpy as np

N_REP = 20
TAUS = [1e-2, 2e-2, 3e-2, 5e-2, 1e-1]
HEAVY = 0.90


def concentration(mask, observed, heavy=HEAVY):
    total = 0
    for d in range(mask.ndim):
        m = np.moveaxis(mask, d, -1).reshape(-1, mask.shape[d])
        o = np.moveaxis(observed, d, -1).reshape(-1, mask.shape[d])
        obs = o.sum(axis=1); hit = (m & o).sum(axis=1)
        frac = np.where(obs > 0, hit / np.maximum(obs, 1), 0.0)
        total += int(((frac >= heavy) & (obs > 0)).sum())
    return total


def pick(masks, observed, amended):
    i, c_prev = 0, concentration(masks[0], observed)
    for j in range(1, len(masks)):
        c = concentration(masks[j], observed)
        empty = masks[i].sum() == 0
        if c > c_prev or (amended and empty):
            i, c_prev = j, c
        else:
            break
    return i


def gen(dims, rep, rank, sparse, zero_frac=0.70):
    rng = np.random.default_rng(rep); F = []
    for d in dims:
        A = rng.exponential(size=(d, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            e = A.sum(1) == 0
            A[e, rng.integers(rank, size=e.sum())] = rng.exponential(size=e.sum())
        F.append(A)
    X = F[0] @ F[1].T if len(dims) == 2 else np.einsum("ir,jr,kr->ijk", *F)
    sup = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[sup].mean() * rng.random(X.shape) * sup, 0.0)


def run(repo, dims, cells, label):
    sys.path.insert(0, repo)
    for mod in [m for m in list(sys.modules) if m.startswith("enainem")]:
        del sys.modules[mod]
    from enainem import EnAInem
    print(f"\n######## {label} ########")
    print(f"{'data':7s} {'corruption':11s} | {'blind/trim: fixed':>18s} "
          f"{'plain rule':>12s} {'AMENDED':>10s}")
    for name, sparse, kind, mk in cells:
        res = {"fixed": [], "plain": [], "amended": []}
        for rep in range(N_REP):
            X = gen(dims, rep, 3, sparse)
            Xc, bad = mk(X, rep)
            observed = ~np.isnan(Xc)
            masks = []
            for tau in TAUS:
                m = EnAInem(n_components=3, robust=True, adaptive_tau=False, target_polish_tau=tau,
                            random_state=20_000 + rep)
                m.fit_transform(Xc)
                masks.append(m.outliers_.copy())
            for key, idx in (("fixed", 0),
                             ("plain", pick(masks, observed, False)),
                             ("amended", pick(masks, observed, True))):
                res[key].append(int(masks[idx].sum()) if kind == "none"
                                else int((masks[idx] & bad).sum() == 0))
        agg = (lambda v: int(np.median(v))) if kind == "none" else sum
        print(f"{'sparse' if sparse else 'dense':7s} {name:11s} | "
              f"{agg(res['fixed']):18d} {agg(res['plain']):12d} "
              f"{agg(res['amended']):10d}")
    sys.path.remove(repo)


def mk_matrix(kind, n_cols=3, mag=12.0):
    def f(X, rep):
        rng = np.random.default_rng(10_000 + rep)
        bad = np.zeros(X.shape, bool)
        if kind == "none": return X.copy(), bad
        if kind == "scattered":
            bad.ravel()[rng.choice(X.size, 40, replace=False)] = True
        else:
            bad[:, rng.choice(25, n_cols, replace=False)] = True
        Xc = X.copy(); Xc[bad] = X.max() * mag
        return Xc, bad
    return f


def mk_tensor(kind):
    def f(X, rep):
        rng = np.random.default_rng(10_000 + rep)
        bad = np.zeros(X.shape, bool)
        if kind == "none": return X.copy(), bad
        if kind == "scattered":
            bad.ravel()[rng.choice(X.size, 160, replace=False)] = True
        elif kind == "fiber":
            flat = rng.choice(40 * 25, 120, replace=False)
            ii, jj = np.unravel_index(flat, (40, 25)); bad[ii, jj, :] = True
        else:
            for k in rng.choice(12, 1, replace=False): bad[:, :, k] = True
        Xc = X.copy(); Xc[bad] = X.max() * 12.0
        return Xc, bad
    return f


run(MREPO, (120, 25),
    [("none", False, "none", mk_matrix("none")),
     ("none", True, "none", mk_matrix("none")),
     ("scattered", False, "scattered", mk_matrix("scattered")),
     ("scattered", True, "scattered", mk_matrix("scattered")),
     ("col 12%", False, "column", mk_matrix("column")),
     ("col 12%", True, "column", mk_matrix("column")),
     ("col 24%", True, "column", mk_matrix("column", 6))],
    "MATRICES -- amendment must change nothing")

run(TREPO, (40, 25, 12),
    [("none", False, "none", mk_tensor("none")),
     ("none", True, "none", mk_tensor("none")),
     ("scattered", True, "scattered", mk_tensor("scattered")),
     ("fiber", True, "fiber", mk_tensor("fiber")),
     ("slice", True, "slice", mk_tensor("slice"))],
    "THREE-WAY -- the case the amendment is for")
print("\nclean rows are TRIMMED COUNTS; all others BLIND COUNTS out of 20.")
