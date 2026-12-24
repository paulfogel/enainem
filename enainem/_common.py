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
from sklearn.decomposition._cdnmf_fast import _update_cdnmf_fast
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


def _my_update_coordinate_descent(X, W, XHt, HHt, l1_reg, l2_reg, shuffle, random_state):
    """One sweep of cyclic coordinate descent over the components of one mode.

    A customized copy of scikit-learn's ``_update_coordinate_descent`` from
    ``_nmf``: there the Gram matrices are computed inside, here ``XHt`` and
    ``HHt`` are passed in, because ``_fit_coordinate_descent`` already holds
    them for every mode in its running buffer.

    The W/H notation is scikit-learn's, kept rather than enAInem's ``B[dim]``
    so that this stays readable beside the original. ``W`` is the factor of
    the mode being updated; the caller loops over the modes.
    """
    n_components = XHt.shape[1]

    # HHt = np.dot(Ht.T, Ht)
    # XHt = safe_sparse_dot(X, Ht)

    # L2 regularization corresponds to increase of the diagonal of HHt
    if l2_reg != 0.0:
        # adds l2_reg only on the diagonal
        HHt.flat[:: n_components + 1] += l2_reg
    # L1 regularization corresponds to decrease of each element of XHt
    if l1_reg != 0.0:
        XHt -= l1_reg

    if shuffle:
        permutation = random_state.permutation(n_components)
    else:
        permutation = np.arange(n_components)
    # The following seems to be required on 64-bit Windows w/ Python 3.5.
    permutation = np.asarray(permutation, dtype=np.intp)
    return _update_cdnmf_fast(W, HHt, XHt, permutation)
