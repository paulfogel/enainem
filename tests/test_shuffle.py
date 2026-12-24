"""shuffle: the order in which the solver visits the components.

Off by default, where the fit with ``init='nndsvd'`` is deterministic. On, the
order is redrawn at every sweep from ``random_state``, so refitting over seeds
shows how far a solution depends on that order.
"""
import warnings

import numpy as np

from enainem import EnAInem


def _tensor():
    rng = np.random.default_rng(1)
    F = [rng.exponential(size=(n, 4)) for n in (30, 12, 8)]
    X = np.einsum("ir,jr,kr->ijk", *F)
    return X + 0.3 * X.mean() * rng.random(X.shape)


def _fit(X, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EnAInem(n_components=4, **kw).fit_transform(
            [v.copy() for v in X] if isinstance(X, list) else X.copy())


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a["factors"], b["factors"]))


def test_off_by_default_and_the_seed_then_changes_nothing():
    X = _tensor()
    assert _same(_fit(X, random_state=0), _fit(X, random_state=7))
    assert _same(_fit(X), _fit(X, shuffle=False))


def test_on_it_is_reproducible_for_a_seed_and_varies_across_seeds():
    X = _tensor()
    a, b = _fit(X, shuffle=True, random_state=3), _fit(X, shuffle=True, random_state=3)
    c = _fit(X, shuffle=True, random_state=4)
    assert _same(a, b)
    assert not _same(a, c)
    assert not _same(a, _fit(X))
    # a different order is a different path, not a different quality of fit
    assert abs(a["relative_error"] - c["relative_error"]) < 0.01


def test_it_reaches_every_solver():
    X = _tensor()
    Xn = X.copy()
    Xn[np.random.default_rng(0).random(X.shape) < 0.1] = np.nan
    M = X[:, :, 0]
    views = [M[:, :6], M[:, 6:]]
    for data, kw in ((Xn, dict(force_all_finite=False)),       # missing values
                     (M, dict(robust=True)),                    # robust
                     (views, {})):                              # ISM inner fits
        a = _fit(data, shuffle=True, random_state=3, **kw)
        b = _fit(data, shuffle=True, random_state=4, **kw)
        assert not _same(a, b), kw
        assert np.isfinite(a["relative_error"])
