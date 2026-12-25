"""Hold out entries, fit the rest, and say how the hidden ones are predicted."""

import numpy as np
from sklearn.utils import check_random_state

from ._common import EPSILON, norm, _generate_tensor
from ._hals import _fit_coordinate_descent

# Share of the observed entries hidden when ``holdout=True``.
_HOLDOUT = 0.10


def _fraction(holdout) -> float:
    """``holdout`` as a share: False is 0, True the default, a number itself."""
    if holdout is True:
        return _HOLDOUT
    return float(holdout) if holdout else 0.0


def _hide(X, fraction, rng):
    """Observed entries to hide, drawn at random."""
    return ~np.isnan(X) & (rng.random_sample(X.shape) < fraction)


def _relative_error(X, fitted, where) -> float:
    if not where.any():
        return float("nan")
    return float(norm(X[where] - fitted[where]) / max(norm(X[where]), EPSILON))


def _fit_with_holdout(X, B, update, l1_reg, l2_reg, tol, max_iter,
                      random_state, verbose, shuffle=False,
                      fraction=_HOLDOUT, start=None, info=None):
    """The regular fit, scored on entries hidden from it.

    A share of the observed entries is hidden, the rest is fitted, and the
    relative error on the hidden entries goes to ``info["holdout_error"]``.
    The fit then continues on every entry from where it stands. ``start``,
    when given, builds the starting point from the data without the hidden
    entries. Returns what ``_fit_coordinate_descent`` does.
    """
    hidden = _hide(X, fraction, check_random_state(random_state))
    train = np.where(hidden, np.nan, X)
    if start is not None:
        B = start(train)
    B, n_iter, _, _ = _fit_coordinate_descent(
        train, B, update, l1_reg, l2_reg, tol, max_iter, random_state,
        verbose, shuffle=shuffle,
    )
    error = _relative_error(X, _generate_tensor(B), hidden)
    if info is not None:
        info["holdout_error"] = error
    if verbose >= 1:
        print(f"hold-out: relative error {error:.3g} on "
              f"{int(hidden.sum())} hidden entries")
    B, n_iter_all, violation, relative_error = _fit_coordinate_descent(
        X, B, update, l1_reg, l2_reg, tol, max_iter, random_state, verbose,
        shuffle=shuffle,
    )
    return B, max(n_iter, n_iter_all), violation, relative_error
