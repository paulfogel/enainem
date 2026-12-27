"""Primitives shared by every solver in the package.

A leaf: it imports nothing from enAInem. Everything here was in ``core`` and
had to be imported from inside functions by ``_polish`` and ``_weighted``,
because ``core`` imports them in turn. Moving it here makes the dependency
graph acyclic and those imports ordinary.
"""

from functools import reduce
from typing import Tuple

import numpy as np
from scipy.linalg import khatri_rao
from numpy.typing import NDArray
from sklearn.decomposition._nmf import norm

EPSILON = np.finfo(np.float32).eps


class ConvergenceWarning(UserWarning):
    """Custom warning to capture convergence problems"""


class OptimizationWarning(UserWarning):
    """Custom warning to capture optimization problems"""


class DivergedFitError(RuntimeError):
    """Every refit of a robust fit ran away from the data; no solution exists."""


class UnverifiedFitError(RuntimeError):
    """A fit failed its check on held-out entries (``holdout_cut``)."""


def custom_showwarning(message, category, filename, lineno, file=None, line=None):
    print(f"{category.__name__}: {message}")


def _generate_tensor(
        B: list[NDArray]
    ) -> NDArray:
    """Reconstruct the tensor as the sum of outer products over components.

    Parameters
    ----------
    B: list[NDArray]
        One factor matrix per mode, each of shape (dim, n_components).

    Returns
    -------
    NDArray
        The reconstruction, of shape (B[0].shape[0], ..., B[-1].shape[0]) --
        the shape of the data the factors were fitted to.
    """
    X_shape = [B[dim].shape[0] for dim in range(len(B))]
    # All modes but the last in one Khatri-Rao product, then a single matrix
    # product with the last: for a matrix this is B[0] @ B[1].T.
    head = B[0] if len(B) == 2 else reduce(khatri_rao, B[:-1])
    return (head @ B[-1].T).reshape(X_shape)


def _scale_anchor(l1_reg, l2_reg, update) -> Tuple:
    """Where the scale of unpenalized modes goes when only some are penalized.

    Returns ``(anchor, free)``: ``free`` holds the modes that are updated and
    carry no penalty, ``anchor`` the penalized mode that takes their scale.
    ``anchor`` is None when there is nothing to pin -- no penalty at all, or
    one on every updated mode. See DECISIONS.md, "Partial penalties".
    """
    n_dims = len(update)
    penalized = [l1_reg[d] != 0.0 or l2_reg[d] != 0.0 for d in range(n_dims)]
    free = [d for d in range(n_dims) if update[d] and not penalized[d]]
    paying = [d for d in range(n_dims) if update[d] and penalized[d]]
    if not free or not paying:
        return None, []
    return paying[0], free


def _pin_scale(B: list, dim: int, anchor: int, avg: float) -> None:
    """Reset the columns of ``B[dim]`` to a fixed length, in place.

    Each column is brought back to root mean square ``avg`` and ``B[anchor]``
    takes the factor, so the reconstruction is unchanged. An all-zero column
    is left alone.
    """
    c = np.linalg.norm(B[dim], axis=0) / (avg * np.sqrt(B[dim].shape[0]))
    c[c < EPSILON] = 1.0
    B[dim] /= c
    B[anchor] *= c


def _factor_change(B: list, B_prev: list) -> float:
    """Total absolute change of the factors over one sweep."""
    return float(sum(np.abs(b - p).sum() for b, p in zip(B, B_prev)))

