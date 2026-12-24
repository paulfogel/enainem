"""Regularization of NTF: the arithmetic, and that a partial penalty holds.

A penalty on some modes only can be escaped through the scale of the others:
shrink the penalized factor, grow an unpenalized one, and the fit is unchanged
while the penalty vanishes. The solvers pin the scale of the unpenalized modes
to prevent it. Rationale and figures: experiments/robust_polish/DECISIONS.md,
"Partial penalties".
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from enainem import EnAInem

R = 3


def _tensor(seed=3, shape=(30, 20, 10)):
    """Rank-3 tensor whose mode-0 factor is sparse; returns it with that factor."""
    rng = np.random.default_rng(seed)
    A = rng.exponential(size=(shape[0], R)) * (rng.random((shape[0], R)) < 0.4)
    rest = [rng.exponential(size=(n, R)) for n in shape[1:]]
    X = np.einsum("ir,jr,kr->ijk", A, *rest)
    X += 0.02 * X.mean() * rng.random(X.shape)
    return X, A


def _fit(X, alpha=None, l1_ratio=1.0, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EnAInem(n_components=R, **kw).fit_transform(
            X.copy(), alpha=alpha, l1_ratio=l1_ratio)


def _matched(F, A):
    """Columns of F reordered to line up with those of A."""
    unit = lambda M: M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)
    _, cols = linear_sum_assignment(-(unit(A).T @ unit(F)))
    return F[:, cols]


def test_scaling_follows_the_other_modes():
    X = np.ones((4, 5, 6))
    l1, l2 = EnAInem(n_components=2)._compute_regularization(X, [0.1, 0.2, 0.0], 0.25)
    # mode d is scaled by the product of the sizes of the other modes
    np.testing.assert_allclose(l1, [0.1 * 30 * 0.25, 0.2 * 24 * 0.25, 0.0])
    np.testing.assert_allclose(l2, [0.1 * 30 * 0.75, 0.2 * 24 * 0.75, 0.0])


def test_bad_alpha_is_refused():
    X, _ = _tensor()
    with pytest.raises(ValueError, match="one value per mode"):
        _fit(X, alpha=[0.1, 0.1])
    with pytest.raises(ValueError, match="range 0 to 1"):
        _fit(X, alpha=[2, 0, 0])
    with pytest.raises(ValueError, match="l1_ratio"):
        EnAInem(n_components=R)._compute_regularization(X, [0.1, 0, 0], 1.5)


def test_integers_and_arrays_are_accepted():
    X, _ = _tensor()
    a = _fit(X, alpha=[1, 0, 0])["relative_error"]
    b = _fit(X, alpha=np.array([1.0, 0.0, 0.0]))["relative_error"]
    assert a == b


def test_pure_l2_is_a_penalty():
    # It used to be computed from the L1 term and came out as zero.
    X, _ = _tensor()
    plain = _fit(X)
    ridge = _fit(X, alpha=[0.5, 0.5, 0.5], l1_ratio=0.0)
    assert ridge["relative_error"] > 1.5 * plain["relative_error"]
    shrink = lambda r: sum(np.abs(f).sum() for f in r["factors"])
    assert shrink(ridge) < shrink(plain)


def test_a_partial_penalty_does_not_fade_with_iterations():
    X, _ = _tensor()
    short = _fit(X, alpha=[0.01, 0, 0], tol=0, max_iter=300)
    long_ = _fit(X, alpha=[0.01, 0, 0], tol=0, max_iter=6000)
    for a, b in zip(short["factors"], long_["factors"]):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)


def test_a_partial_penalty_recovers_the_sparse_factor():
    X, A = _tensor()
    res = _fit(X, alpha=[0.01, 0, 0], max_iter=2000)
    F = _matched(res["factors"][0], A)
    found, true = F < 1e-12, A == 0
    assert (found & ~true).sum() == 0          # nothing real is zeroed
    assert (found & true).sum() >= 0.9 * true.sum()
    assert res["relative_error"] < 0.01
    assert res["n_iter"] < 2000                # it converges, on the factor change


def test_unpenalized_modes_keep_a_fixed_scale():
    X, _ = _tensor()
    res = _fit(X, alpha=[0.01, 0, 0])
    avg = (X.mean() / R) ** (1 / 3)
    for f in res["factors"][1:]:
        rms = np.linalg.norm(f, axis=0) / np.sqrt(f.shape[0])
        np.testing.assert_allclose(rms, avg, rtol=1e-8)


def test_no_penalty_and_full_penalty_are_untouched_by_the_pinning():
    # Nothing is pinned unless some updated mode is penalized and another is not.
    from enainem._common import _scale_anchor
    assert _scale_anchor([0, 0, 0], [0, 0, 0], [True] * 3) == (None, [])
    assert _scale_anchor([1, 1, 1], [0, 0, 0], [True] * 3) == (None, [])
    assert _scale_anchor([1, 0, 0], [0, 0, 0], [True] * 3) == (0, [1, 2])
    # a mode held fixed neither pays nor absorbs
    assert _scale_anchor([1, 0, 0], [0, 0, 0], [False, True, True]) == (None, [])
    assert _scale_anchor([0, 1, 0], [0, 0, 0], [True, True, False]) == (1, [0])


def test_a_partial_penalty_holds_with_missing_values():
    X, A = _tensor()
    rng = np.random.default_rng(0)
    Xn = X.copy()
    Xn[rng.random(X.shape) < 0.1] = np.nan
    kw = dict(alpha=[0.01, 0, 0], force_all_finite=False, tol=0)
    short, long_ = _fit(Xn, max_iter=300, **kw), _fit(Xn, max_iter=3000, **kw)
    for a, b in zip(short["factors"], long_["factors"]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8)
    F = _matched(long_["factors"][0], A)
    assert ((F < 1e-12) & (A != 0)).sum() == 0
    assert ((F < 1e-12) & (A == 0)).sum() >= 0.9 * (A == 0).sum()


def test_a_penalty_runs_under_robust():
    rng = np.random.default_rng(1)
    A = rng.exponential(size=(60, R)) * (rng.random((60, R)) < 0.5)
    X = A @ rng.exponential(size=(R, 20)) + 0.01
    res = _fit(X, alpha=[0.01, 0], robust=True)
    assert np.isfinite(res["relative_error"]) and res["relative_error"] < 0.1
