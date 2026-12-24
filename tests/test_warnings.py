"""The convergence warning is off unless asked for, and nothing else is."""
import warnings

import numpy as np

from enainem import EnAInem


def _messages(model, X):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_transform(X)
    return [str(w.message) for w in caught]


def _matrix():
    rng = np.random.default_rng(0)
    return rng.exponential(size=(40, 3)) @ rng.exponential(size=(3, 8))


def _views():
    X = _matrix()
    return [X[:, :4].copy(), X[:, 4:].copy()]


def test_ntf_is_silent_by_default_and_warns_on_request():
    X = _matrix()
    # Two iterations cannot converge, so the warning is due in both fits.
    quiet = _messages(EnAInem(n_components=3, max_iter=2), X)
    loud = _messages(EnAInem(n_components=3, max_iter=2, warn_convergence=True), X)
    assert not any("Maximum number of iterations" in m for m in quiet)
    assert any("Maximum number of iterations" in m for m in loud)


def test_ism_inner_fits_follow_the_flag():
    quiet = _messages(EnAInem(n_components=2, max_iter=2), _views())
    loud = _messages(EnAInem(n_components=2, max_iter=2, warn_convergence=True), _views())
    assert not any("Maximum number of iterations" in m for m in quiet)
    assert any("Maximum number of iterations" in m for m in loud)


def test_other_warnings_are_not_silenced():
    # robust on ISM warns that it is not applied; that must still be heard.
    msgs = _messages(EnAInem(n_components=2, robust=True), _views())
    assert any("robust" in m.lower() or "outlier" in m.lower() for m in msgs)


def test_the_callers_filters_are_restored():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        before = list(warnings.filters)
        EnAInem(n_components=3, max_iter=2).fit_transform(_matrix())
        assert list(warnings.filters) == before
