"""Polished-target centre: mean (implemented) against median (published), 25 Dec 2026.

arXiv:2507.10484 specifies the global MEDIAN in the polished target, Eq. 9,
"due to its greater robustness to outliers". enainem/_polish.py uses the MEAN,
in both the complete-data and the masked stage-1 path. This settles which is
right by measurement rather than by assertion. Both run with the threshold rule,
the default.

Builds a median-centred COPY of the package under /tmp and runs both through
the public API. The repository is not modified.

Result: immaterial. The sensitivity lives in the weight, not the centre --
once an entry's weight is negligible the two targets differ by a constant that
the factorization absorbs.

Run:  python 06_polish_centre.py /path/to/enainem-repo /path/to/pmc_*.npy_dir
"""
import subprocess, sys, shutil, pathlib

REPO = sys.argv[1] if len(sys.argv) > 1 else "."
PMC = sys.argv[2] if len(sys.argv) > 2 else "."

COPY = "/tmp/pkg_median"
shutil.rmtree(COPY, ignore_errors=True)
shutil.copytree(REPO, COPY,
                ignore=shutil.ignore_patterns("__pycache__", ".git", "dist", "*.egg-info"))
p = pathlib.Path(COPY) / "enainem" / "_polish.py"
s = p.read_text()
assert s.count("    avg = np.mean(X)\n") == 1, "source already patched -- aborting"
assert s.count("    avg = np.nanmean(X)\n") == 1, "source already patched -- aborting"
s = s.replace("    avg = np.mean(X)\n", "    avg = np.median(X)\n", 1)
s = s.replace("    avg = np.nanmean(X)\n", "    avg = np.nanmedian(X)\n", 1)
p.write_text(s)

INNER = r'''
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np
from enainem import EnAInem

def gen(rep, rank=3, sparse=False, frac=0.70):
    rng = np.random.default_rng(rep)
    F = []
    for d in (120, 25):
        A = rng.exponential(size=(d, rank))
        if sparse:
            A[rng.random(A.shape) < frac] = 0.0
            A[A.sum(1) == 0, rng.integers(rank)] = rng.exponential()
        F.append(A)
    X = F[0] @ F[1].T
    nz = (X > 0) if sparse else np.ones(X.shape, bool)
    return np.maximum(X + 0.02 * X[nz].mean() * rng.random(X.shape) * nz, 0)

print(f"{'data':7s} {'kind':5s} {'min caught':>11s} {'max false':>10s} "
      f"{'median NRMSE':>13s} {'worst':>9s}")
for sparse in (False, True):
    for kind in ("scat", "col"):
        ca, fp, es = [], [], []
        for rep in range(20):
            X = gen(rep, sparse=sparse)
            rr = np.random.default_rng(100 + rep)
            bad = np.zeros(X.shape, bool)
            if kind == "scat":
                bad.ravel()[rr.choice(X.size, 40, replace=False)] = True
            else:
                bad[:, rr.choice(25, 3, replace=False)] = True
            Xc = X.copy(); Xc[bad] = X.max() * 12
            m = EnAInem(n_components=3, robust=True, random_state=1000 + rep)
            r = m.fit_transform(Xc)
            rec = r["B"][0] @ r["B"][1].T
            ca.append(100 * (m.outliers_ & bad).sum() / bad.sum())
            fp.append(int((m.outliers_ & ~bad).sum()))
            es.append(np.sqrt(((X[~bad] - rec[~bad]) ** 2).mean()) / X[~bad].std())
        print(f"{'sparse' if sparse else 'dense':7s} {kind:5s} {min(ca):10.0f}% "
              f"{max(fp):10d} {np.median(es):13.4f} {max(es):9.4f}")

try:
    C = np.hstack([np.load(f"{sys.argv[2]}/pmc_male.npy"),
                   np.load(f"{sys.argv[2]}/pmc_female.npy")])
except OSError as exc:
    print(f"\nPMC arrays not found ({exc}); synthetic cells above still stand.")
else:
    m = EnAInem(n_components=10, robust=True, random_state=2); m.fit_transform(C)
    nz = int((C > 0).sum())
    print(f"\nPMC untouched: discards {int(m.outliers_.sum())} of {nz} nonzero "
          f"({100 * m.outliers_.sum() / nz:.2f}%)")
'''

for label, path in (("MEAN  (as implemented)", REPO), ("MEDIAN (as published)", COPY)):
    print("=" * 62); print(label); print("=" * 62)
    r = subprocess.run([sys.executable, "-c", INNER, path, PMC],
                       capture_output=True, text=True)
    print(r.stdout or r.stderr[-800:])
