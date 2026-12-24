"""A penalty on some modes only: why the scale of the others is pinned.

Run:  python partial_penalty.py /path/to/enainem-repo

Rank-3 tensor, 30 x 20 x 10, whose mode-1 factor has 53 zeros among 90
entries. L1 penalty on mode 1 alone.

Part 1 switches the pinning off and shows the penalty fading as iterations
grow, the unpenalized mode absorbing the scale. Part 2 is the package as it
is. Part 3 scans the strength. Expected figures are printed underneath.
"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.optimize import linear_sum_assignment
import enainem._hals as hals
from enainem import EnAInem

R = 3
rng = np.random.default_rng(3)
A = rng.exponential(size=(30, R)) * (rng.random((30, R)) < 0.4)
X = np.einsum("ir,jr,kr->ijk", A, rng.exponential(size=(20, R)),
              rng.exponential(size=(10, R)))
X += 0.02 * X.mean() * rng.random(X.shape)

def fit(alpha, **kw):
    return EnAInem(n_components=R, **kw).fit_transform(X.copy(), alpha=alpha)

def line(r):
    F = r["factors"]
    return (f"zeros {int((F[0] < 1e-12).sum()):2d}   L1 norms "
            + "  ".join(f"{np.abs(f).sum():9.1f}" for f in F))

pinned = hals._scale_anchor
for title, anchor in (("1. pinning off", lambda *a: (None, [])),
                      ("2. pinning on (the package)", pinned)):
    hals._scale_anchor = anchor
    print(title)
    for it in (20, 200, 2000, 20000):
        print(f"   {it:6d} iterations   {line(fit([0.01, 0, 0], tol=0, max_iter=it))}")
hals._scale_anchor = pinned

print("3. strength, at the default tol")
unit = lambda M: M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)
for a in (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
    r = fit([a, 0, 0] if a else None, max_iter=5000)
    F = r["factors"][0]
    F = F[:, linear_sum_assignment(-(unit(A).T @ unit(F)))[1]]
    z = F < 1e-12
    print(f"   alpha {a:<6g} n_iter {r['n_iter']:3d}  rel.err {r['relative_error']:.4f}"
          f"  zeros {int(z.sum()):2d}  true {int((z & (A == 0)).sum()):2d}"
          f"  false {int((z & (A != 0)).sum())}")
print("""
expected
1. pinning off
       20 iterations   zeros 35   L1 norms      88.3       76.6       25.1
      200 iterations   zeros 25   L1 norms      53.6      167.9       25.0
     2000 iterations   zeros  5   L1 norms      18.8     1597.9       24.5
    20000 iterations   zeros  2   L1 norms       3.1    32808.3       23.7
2. pinning on (the package)
       20 iterations   zeros 47   L1 norms     132.1       41.4       19.1
      200 iterations   zeros 53   L1 norms     132.1       41.4       19.1
     2000 iterations   zeros 53   L1 norms     132.1       41.4       19.1
    20000 iterations   zeros 53   L1 norms     132.1       41.4       19.1
3. strength: 53 true zeros found with none false at alpha 0.01 and 0.03""")
