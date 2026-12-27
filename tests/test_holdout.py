"""holdout: entries hidden from the fit and how well it predicts them."""
import warnings

import numpy as np
import pytest

import enainem._polish as polish
from enainem import EnAInem, UnverifiedFitError
from enainem._holdout import _fraction, _hide


def low_rank(shape, rank=3, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    factors = [rng.exponential(size=(n, rank)) for n in shape]
    letters = "ijk"[:len(shape)]
    X = np.einsum(",".join(f"{c}r" for c in letters) + "->" + letters, *factors)
    return X + noise * X.mean() * rng.random(shape)


def test_off_by_default_and_nothing_reported():
    X = low_rank((60, 20))
    a = EnAInem(n_components=3)
    b = EnAInem(n_components=3, holdout=False)
    ra, rb = a.fit_transform(X), b.fit_transform(X)
    assert not hasattr(a, "holdout_error_")
    for fa, fb in zip(ra["factors"], rb["factors"]):
        assert np.array_equal(fa, fb)


@pytest.mark.parametrize("shape", [(60, 20), (20, 15, 8)])
def test_reports_a_small_error_at_the_right_rank(shape):
    X = low_rank(shape)
    model = EnAInem(n_components=3, holdout=True)
    res = model.fit_transform(X)
    assert model.holdout_error_ < 0.05
    # the returned fit is on every entry, and as good as the regular one
    plain = EnAInem(n_components=3).fit_transform(X)
    assert res["relative_error"] < plain["relative_error"] + 0.01


def test_error_tells_a_rank_too_low_from_the_right_one():
    X = low_rank((60, 20))
    errors = {}
    for rank in (1, 3):
        model = EnAInem(n_components=rank, holdout=True)
        model.fit_transform(X)
        errors[rank] = model.holdout_error_
    assert errors[1] > 10 * errors[3]


def test_true_is_ten_percent_and_a_number_is_that_share():
    assert _fraction(False) == 0.0
    assert _fraction(True) == 0.10
    assert _fraction(0.25) == 0.25
    X = np.ones((200, 200))
    X[0, 0] = np.nan
    hidden = _hide(X, 0.25, np.random.RandomState(0))
    assert not hidden[0, 0]                       # a missing entry is never hidden
    assert abs(hidden.mean() - 0.25) < 0.01


def test_missing_entries_are_supported():
    X = low_rank((60, 20))
    X[np.random.default_rng(1).random(X.shape) < 0.1] = np.nan
    model = EnAInem(n_components=3, holdout=True, force_all_finite=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_transform(X)
    assert model.holdout_error_ < 0.05


@pytest.mark.parametrize("value", [0.0, 0.7, -0.1, "yes"])
def test_invalid_values_are_refused(value):
    with pytest.raises(Exception):
        EnAInem(n_components=2, holdout=value).fit_transform(low_rank((30, 10)))


def test_ignored_with_a_warning_for_ism():
    X = low_rank((60, 20))
    with pytest.warns(UserWarning, match="holdout applies to NTF only"):
        EnAInem(n_components=2, n_embed=2, holdout=True).fit_transform(
            [X[:, :10], X[:, 10:]])


def test_without_a_cut_the_error_is_reported_never_refused():
    X = low_rank((60, 20))
    X[:, 3] = X.max() * 10
    plain = EnAInem(n_components=3, robust=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain.fit_transform(X)
        assert plain.holdout_error_ is None       # not held out unless asked
        model = EnAInem(n_components=3, robust=True, holdout=True)
        model.fit_transform(X)
    assert model.holdout_error_ < 0.05
    assert model.outliers_[:, 3].all()


def test_a_cut_requires_holdout():
    with pytest.raises(ValueError, match="holdout_cut requires holdout"):
        EnAInem(n_components=3, holdout_cut=0.05).fit_transform(low_rank((30, 10)))


@pytest.mark.parametrize("shape", [(60, 20), (20, 15, 8)])
@pytest.mark.parametrize("robust", [False, True])
def test_a_cut_refuses_any_fit_alike(shape, robust):
    """Matrix or tensor, robust or not: same rule."""
    X = low_rank(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = EnAInem(n_components=3, robust=robust, holdout=True)
        report.fit_transform(X)                    # the documented way to a cut
        cut = 1.5 * report.holdout_error_
        passing = EnAInem(n_components=3, robust=robust, holdout=True, holdout_cut=cut)
        passing.fit_transform(X)
        assert passing.holdout_error_ == report.holdout_error_
        failing = EnAInem(n_components=3, robust=robust, holdout=True, holdout_cut=1e-9)
        with pytest.raises(UnverifiedFitError, match="2 random draws"):
            failing.fit_transform(X)
    assert failing.holdout_error_ > 1e-9


def test_robust_tensor_is_tried_on_a_second_draw(monkeypatch):
    X = low_rank((20, 15, 8))
    calls = []
    judge = polish._fit_and_judge

    def first_fails(*args, **kwargs):
        out = judge(*args, **kwargs)
        calls.append(out[3])
        return out if len(calls) > 1 else out[:3] + (1.0,) + out[4:]

    monkeypatch.setattr(polish, "_fit_and_judge", first_fails)
    model = EnAInem(n_components=3, robust=True, holdout=True, holdout_cut=0.05)
    model.fit_transform(X)
    assert len(calls) == 2
    assert model.holdout_error_ == calls[1] < 0.05


def test_robust_tensor_is_refused_after_two_draws(monkeypatch):
    X = low_rank((20, 15, 8))
    calls = []
    judge = polish._fit_and_judge
    monkeypatch.setattr(polish, "_fit_and_judge",
                        lambda *a, **k: calls.append(1) or judge(*a, **k))
    model = EnAInem(n_components=3, robust=True, holdout=True, holdout_cut=1e-9)
    with pytest.raises(UnverifiedFitError, match="2 random draws"):
        model.fit_transform(X)
    assert len(calls) == 2
    assert model.holdout_error_ is not None and model.used_ is not None


def test_a_fit_accepted_on_its_first_draw_is_the_fit_without_a_cut():
    X = low_rank((20, 15, 8))
    model = EnAInem(n_components=3, robust=True, holdout=True, holdout_cut=0.05)
    out = model.fit_transform(X)
    hidden = (np.random.RandomState(0).random_sample(X.shape) < 0.10)
    assert model.used_[hidden].any()              # hidden entries came back
    other = EnAInem(n_components=3, robust=True, holdout=0.10)
    same = other.fit_transform(X)
    assert model.holdout_error_ == other.holdout_error_
    assert all(np.array_equal(a, b) for a, b in zip(out["B"], same["B"]))


def test_nndsvda_has_no_zero_and_second_stage_follows_init():
    rng = np.random.default_rng(3)
    X = rng.random((30, 12)) @ np.diag([3.0, 2.0, 1.0, 0.5] + [0.0] * 8) @ rng.random((12, 12)) + 0.01
    from enainem._init import _initialize_ntf
    plain = _initialize_ntf(X, 3, None, "nndsvd", False)
    filled = _initialize_ntf(X, 3, None, "nndsvda", False)
    assert any((b == 0).any() for b in plain) and not any((b == 0).any() for b in filled)
    Xc = X.copy()
    Xc[rng.integers(30, size=6), rng.integers(12, size=6)] = 50 * X.max()
    fits = {}
    for init in ("nndsvd", "nndsvda", "random"):
        model = EnAInem(n_components=3, robust=True, init=init, random_state=0)
        B = model.fit_transform(Xc)["B"]
        fits[init] = B[0] @ B[1].T
        assert model.outliers_.sum() >= 6
        assert np.linalg.norm((X - fits[init])[~model.outliers_]) < 0.1 * np.linalg.norm(X)
    assert not np.allclose(fits["nndsvd"], fits["random"], rtol=0, atol=1e-12)
