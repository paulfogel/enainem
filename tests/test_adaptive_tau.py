"""The adaptive threshold and the divergence guard (2.3)."""
import warnings

import numpy as np
import pytest

from enainem import EnAInem
import enainem._polish as polish
from enainem._common import DivergedFitError
from enainem._polish import (_adaptive_mask, _complete_lines, _concentration,
                             _diverged)


def _data(rep, sparse, rank=3, dims=(120, 25), zero_frac=0.70):
    """Matches the generator in experiments/robust_polish/, one rng stream.

    Reseeding for the noise instead of continuing the stream gives different
    data for the same `rep`, and the replicates named in these tests would no
    longer be the ones measured.
    """
    rng = np.random.default_rng(rep)
    factors = []
    for dim in dims:
        A = rng.exponential(size=(dim, rank))
        if sparse:
            A[rng.random(A.shape) < zero_frac] = 0.0
            empty = A.sum(axis=1) == 0
            A[empty, rng.integers(rank, size=empty.sum())] = rng.exponential(
                size=empty.sum())
        factors.append(A)
    X = factors[0] @ factors[1].T
    support = (X > 0) if sparse else np.ones(X.shape, bool)
    noise = 0.02 * X[support].mean() * rng.random(X.shape) * support
    return np.maximum(X + noise, 0.0)


def _column_corrupt(X, rep, n_cols=3, mag=12.0):
    rng = np.random.default_rng(10_000 + rep)
    bad = np.zeros(X.shape, bool)
    bad[:, rng.choice(X.shape[1], n_cols, replace=False)] = True
    Xc = X.copy()
    Xc[bad] = X.max() * mag
    return Xc, bad


def test_adaptive_is_the_default():
    assert EnAInem(n_components=2).adaptive_tau is True


def test_concentration_counts_lines_not_entries():
    observed = np.ones((20, 12), bool)
    keep = np.ones((20, 12), bool)
    assert _concentration(keep, observed)[0] == 0
    keep[:, 2] = False                      # one column wholly masked
    count, chance = _concentration(keep, observed)
    assert count == 1 and chance < 1e-6
    scattered = np.ones((20, 12), bool)
    scattered.ravel()[[0, 7, 13, 22, 31, 44, 51]] = False
    assert _concentration(scattered, observed)[0] == 0


def test_short_fibers_are_not_counted():
    """A 2-entry row is wholly flagged too easily to be evidence."""
    observed = np.ones((50, 2), bool)
    keep = np.ones((50, 2), bool)
    keep[:5] = False                        # five rows wholly masked
    assert _concentration(keep, observed)[0] == 0


def test_complete_lines_flags_the_rest_of_a_concentrated_fiber():
    observed = np.ones((20, 12), bool)
    keep = np.ones((20, 12), bool)
    keep[:19, 3] = False                    # 95% of one column
    keep[0, 0] = False                      # and one stray entry
    out = _complete_lines(keep, observed)
    assert not out[:, 3].any()
    assert out.sum() == keep.sum() - 1


def test_ladder_is_anchored_so_adaptive_is_never_less_sensitive():
    """The lowest rung is the caller's tau, so the mask can only grow."""
    rng = np.random.default_rng(0)
    D = rng.random((40, 15))
    observed = np.ones(D.shape, bool)
    tau = 1e-2
    fixed = (D >= tau) & observed
    adaptive, used = _adaptive_mask(D, observed, 3, tau)
    assert used >= tau
    assert (~adaptive & observed).sum() >= (~fixed & observed).sum()


def test_adaptive_finds_what_the_fixed_threshold_misses():
    """Sparse data, column corruption: the regime the fixed default loses."""
    missed_fixed = 0
    for rep in range(8):
        X = _data(rep, sparse=True)
        Xc, bad = _column_corrupt(X, rep)
        # Both from 0.01, below the default: columns filling 12% of the
        # entries are caught at the default of 0.1 without the rule.
        m = EnAInem(n_components=3, robust=True, adaptive_tau=False,
                    target_polish_tau=1e-2, random_state=20_000 + rep)
        try:
            m.fit_transform(Xc)
            missed_fixed += (m.outliers_ & bad).sum() == 0
        except DivergedFitError:
            pass
        m = EnAInem(n_components=3, robust=True, target_polish_tau=1e-2,
                    random_state=20_000 + rep)
        out = m.fit_transform(Xc)
        assert (m.outliers_ & bad).sum() == bad.sum(), "a planted entry was kept"
        assert not (m.outliers_ & ~bad).any(), "an honest entry was flagged"
        fitted = out["B"][0] @ out["B"][1].T
        nrmse = np.sqrt(((X - fitted)[~bad] ** 2).mean()) / X[~bad].std()
        assert nrmse < 0.02
    assert missed_fixed > 0, "fixed threshold unexpectedly caught every case"


@pytest.mark.parametrize("sparse", [False, True])
def test_adaptive_does_not_move_on_clean_data(sparse):
    for rep in range(4):
        X = _data(rep, sparse=sparse)
        masks = []
        for adaptive in (False, True):
            m = EnAInem(n_components=3, robust=True, adaptive_tau=adaptive,
                        random_state=20_000 + rep)
            m.fit_transform(X)
            masks.append(m.outliers_)
            assert m.tau_ == 0.1
        assert np.array_equal(masks[0], masks[1])


@pytest.mark.parametrize("dims,rank", [((600, 5), 2), ((1500, 2), 1)])
def test_adaptive_does_not_move_when_a_mode_is_short(dims, rank):
    for rep in range(4):
        X = _data(rep, sparse=False, rank=rank, dims=dims)
        m = EnAInem(n_components=rank, robust=True, random_state=20_000 + rep)
        m.fit_transform(X)
        assert m.tau_ == 0.1


def test_tau_reports_the_threshold_used():
    X = _data(0, sparse=False)
    Xc, _ = _column_corrupt(X, 0, n_cols=6)
    m = EnAInem(n_components=3, robust=True, random_state=20_000)
    m.fit_transform(Xc)
    assert m.tau_ > 1e-2


def test_diverged_detects_a_runaway_scale():
    B = [np.ones((5, 2)), np.ones((4, 2))]
    assert not _diverged(B, x_max=10.0)
    assert _diverged(B, x_max=0.01)
    assert not _diverged(B, x_max=0.0)       # no data scale: nothing to judge
    B[0][0, 0] = np.nan
    assert _diverged(B, x_max=10.0)
    assert _diverged(B, x_max=0.0)


def test_scale_guard_rescues_the_diverged_refit():
    """Dense, clean, rank 3, replicate 19: NRMSE 33.74 without the guard."""
    X = _data(19, sparse=False)
    m = EnAInem(n_components=3, robust=True, random_state=20_019)
    out = m.fit_transform(X)
    fitted = out["B"][0] @ out["B"][1].T
    assert np.isfinite(fitted).all()
    assert fitted.max() <= 10.0 * X.max()
    nrmse = np.sqrt(((X - fitted) ** 2).mean()) / X.std()
    assert nrmse < 0.02


def _forced(monkeypatch, kinds):
    """Make refit i come back 'ok', 'nan', or a run-away at kinds[i] x the data."""
    real, calls = polish._fit_weighted_coordinate_descent, []

    def fake(masked, cold, *args, **kwargs):
        kind = kinds[min(len(calls), len(kinds) - 1)]
        calls.append(kind)
        B, n_it, viol, err = real(masked, cold, *args, **kwargs)
        B = [b.copy() for b in B]
        if kind == "nan":
            B[0][0, 0] = np.nan
        elif kind != "ok":
            B[0][0, 0] = kind * np.nanmax(masked) / max(B[1][:, 0].max(), 1e-12)
        return B, n_it, viol, err

    monkeypatch.setattr(polish, "_fit_weighted_coordinate_descent", fake)
    return calls


@pytest.mark.parametrize("kinds", [[500.0], ["nan"], ["nan", 300.0], [300.0, "nan"]])
def test_refuses_when_every_refit_diverges(monkeypatch, kinds):
    calls = _forced(monkeypatch, kinds)
    X = _data(0, sparse=False)
    m = EnAInem(n_components=3, robust=True, random_state=0)
    with pytest.raises(DivergedFitError):
        m.fit_transform(X)
    assert len(calls) == 1 + polish._DIVERGENCE_RETRIES
    # The mask is reported even though no factors are.
    assert m.outliers_.shape == X.shape and m.tau_ == 0.1


@pytest.mark.parametrize("kinds", [[500.0, "ok"], ["nan", "ok"], ["nan", 500.0, "ok"]])
def test_a_sound_refit_is_returned_after_diverged_ones(monkeypatch, kinds):
    calls = _forced(monkeypatch, kinds)
    X = _data(0, sparse=False)
    out = EnAInem(n_components=3, robust=True, random_state=0).fit_transform(X)
    fitted = out["B"][0] @ out["B"][1].T
    assert np.isfinite(fitted).all() and fitted.max() <= 10.0 * X.max()
    assert len(calls) == len(kinds)


def test_a_diverged_refit_never_beats_a_sound_one(monkeypatch):
    calls = _forced(monkeypatch, ["ok", 500.0, "nan", 200.0])
    X = _data(0, sparse=False)
    out = EnAInem(n_components=3, robust=True, random_state=0,
                  n_restarts=4).fit_transform(X)
    fitted = out["B"][0] @ out["B"][1].T
    assert len(calls) == 4 and fitted.max() <= 10.0 * X.max()


def test_default_threshold_depends_on_the_number_of_modes():
    rng = np.random.default_rng(0)
    matrix = rng.random((30, 12)) @ rng.random((12, 12)) + 0.1
    tensor = np.einsum("ir,jr,kr->ijk", rng.random((12, 2)), rng.random((10, 2)), rng.random((8, 2))) + 0.01
    m = EnAInem(n_components=2, robust=True, adaptive_tau=False, random_state=0)
    m.fit_transform(matrix)
    assert m.tau_ == 0.1
    try:
        m.fit_transform(tensor)
    except Exception:
        pass
    assert m.tau_ == 0.01
    m = EnAInem(n_components=2, robust=True, adaptive_tau=False, target_polish_tau=0.05, random_state=0)
    m.fit_transform(matrix)
    assert m.tau_ == 0.05
