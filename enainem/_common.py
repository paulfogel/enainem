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


def custom_showwarning(message, category, filename, lineno, file=None, line=None):
    print(f"{category.__name__}: {message}")


def _ensure_minimum(matrix, epsilon):
    matrix[matrix < epsilon] = epsilon
    return matrix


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
    result = reduce(khatri_rao, B)
    return np.sum(result, axis=1).reshape(X_shape)


def _nan_to_0(A: NDArray) -> NDArray:
    """A copy of `A` with missing entries replaced by zero."""
    out = A.copy()
    out[np.isnan(out)] = 0
    return out


