"""Three-way data on the shipped solver, called directly (the estimator
refuses tensors). 16 cells of 40 x 25 x 12, and a test of a conditioning
diagnostic: does the share of a loading's curvature that the kept entries
carry separate good fits from poor ones?

Run:  python 20_three_way.py /path/to/repo [replicates]
"""
from _harness import *
import enainem._polish as P
from enainem._polish import _fit_polished_coordinate_descent
from enainem._weighted import _unfold, _others_khatri_rao
DIMS = (40, 25, 12)
def stat(B, keep, x_ref, eps=1e-3):
    """Largest masked-entry contribution carried by a loading the kept entries do not determine."""
    s1, rho_min = 0.0, 1.0
    for d in range(len(B)):
        K = _unfold(keep.astype(float), d); H = _others_khatri_rao(B, d)
        tot = (H ** 2).sum(0); rho = (K @ H ** 2) / np.maximum(tot, 1e-300)
        for r in range(H.shape[1]):
            mm = ((1 - K) * H[:, r]).max(axis=1)           # largest other-factor value among masked entries of each line
            contrib = B[d][:, r] * mm / x_ref
            und = rho[:, r] < eps
            if und.any(): s1 = max(s1, float(contrib[und].max()))
            big = contrib > 0.5
            if big.any(): rho_min = min(rho_min, float(rho[big, r].min()))
    return s1, rho_min
def fit3(Xc, rank, rep):
    B0 = [np.ones((n, rank)) for n in Xc.shape]
    try:
        out = _fit_polished_coordinate_descent(Xc, B0, [True] * Xc.ndim, np.zeros(Xc.ndim), np.zeros(Xc.ndim), 1e-6, 200, 20_000 + rep, 0, return_mask=True)
    except DivergedFitError:
        return None, None
    return out[0], out[4]
rows = []
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
for sparse in (False, True):
    for kind in ("none", "scattered", "fiber", "slice"):
        for rank in (3, 15):
            refused, errs = 0, []
            for rep in range(NREP):
                X = generate(rep, rank, sparse, DIMS); Xc, bad = corrupt(X, rep, kind)
                B, keep = fit3(Xc, rank, rep)
                if B is None: refused += 1; continue
                R = recon(B); e = nrmse(X, R, ~bad); s1, rmin = stat(B, keep, Xc[keep].max())
                caught = (~keep & bad).sum() / max(bad.sum(), 1)
                rows.append((sparse, kind, rank, rep, e, s1, rmin, caught, np.isfinite(R).all())); errs.append(e)
            print(f"{'sparse' if sparse else 'dense':6s} {kind:9s} r{rank:<2d} refused {refused:2d}/{NREP} | NRMSE med {np.median(errs) if errs else float('nan'):8.4f} worst {max(errs) if errs else float('nan'):9.4f} | bad(>1) {sum(e>1 for e in errs)} good(<0.1) {sum(e<0.1 for e in errs)}", flush=True)
A = np.array([(r[4], r[5], r[6]) for r in rows]); good, badf, mid = A[:, 0] < 0.1, A[:, 0] > 1, (A[:, 0] >= 0.1) & (A[:, 0] <= 1)
print(f"\naccepted fits {len(A)}: good {good.sum()}, middle {mid.sum()}, bad {badf.sum()}; non-finite accepted {sum(not r[8] for r in rows)}")
for name, col in (("undetermined contribution s1", 1), ("min rho among large contributions", 2)):
    for lab, sel in (("good", good), ("middle", mid), ("bad", badf)):
        if sel.any(): print(f"  {name:36s} {lab:6s} min {A[sel, col].min():.3g}  median {np.median(A[sel, col]):.3g}  max {A[sel, col].max():.3g}")
