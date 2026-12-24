"""Fast-HALS: the ordinary, non-robust solver.

Depends on ``_common`` for primitives and on ``_weighted`` for the
missing-value path. Derivation: experiments/robust_polish/METHODS.md, section 1.
"""

import warnings
from functools import reduce
from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import khatri_rao
from sklearn.decomposition._cdnmf_fast import _update_cdnmf_fast
from sklearn.utils import check_array, check_random_state
from sklearn.utils.extmath import safe_sparse_dot

from ._common import (
    _factor_change,
    _pin_scale,
    _scale_anchor,
    EPSILON,
    ConvergenceWarning,
    norm,
    _generate_tensor,
)
from ._weighted import _fit_weighted_coordinate_descent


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


def _fit_coordinate_descent(
    X: NDArray,
    B: list[NDArray],
    update: list[bool],
    l1_reg: NDArray,
    l2_reg: NDArray,
    tol: float,
    max_iter: int,
    random_state: Union[int, None],
    verbose: int,
    shuffle: bool = False,
) -> Tuple[list[NDArray], int, float]:
    """Compute Non-negative Tensor Factorization with fast HALS.

    Alternates over the modes of B, each mode by a cyclic coordinate descent
    over its components, calling a slight modification of
    ``_update_coordinate_descent`` from scikit-learn's ``_nmf``.

    Unfolding along mode d gives ``X_(d) ~ B_d @ H_d.T`` with
    ``H_d = KR_{i != d} B_i``, which is what lets a matrix method run on a
    tensor. Three things make it fast: the Gram matrix is obtained from
    ``HAD_{i != d} (B_i.T @ B_i)`` without ever forming the Khatri-Rao
    product; those Grams are carried in ``HHt_buffer`` rather than recomputed;
    and each component is solved exactly in closed form, with
    ``b <- max(b, 0)`` exact rather than heuristic. No step size, no line
    search. Convergence is monitored on the projected gradient, which is what
    ``violation`` accumulates. Derivation:
    experiments/robust_polish/METHODS.md, section 1.

    One trap. The two expressions ``B[dim].T @ B[dim]`` below are written
    identically but are NOT the same matrix: the solver updates ``B[dim]`` in
    place between them, so the second sees the updated factor. The buffer must
    hold the product over all modes for the CURRENT factors. Multiplying the
    old Gram back would leave it frozen at its initial value while the
    numerator tracked the current factors, and the fit diverges -- NaN within
    five iterations on a 60 x 24 x 12 array at rank 4.

    Parameters
    ----------
    X : NDArray-like of shape
        Constant matrix.

    B : List of NDArrays
        Initial guess for the solution.

    update : list of booleans, default=True
        update[dim] set to True  B[dim] be estimated from initial guesses.

    l1_reg : NDArray, default= NDArray of 0's.
        L1 regularization parameters for B.

    l2_reg : NDArray, default= NDArray of 0's.
        L2 regularization parameters for B.
  
    tol: float, default=1.e-4
        Tolerance of the stopping condition.
    
    max_iter: int, default=200
        Maximum number of iterations before timing out.

    random_state: int, RandomState instance or None, default=0
        Used when ``init`` == 'random'. Has no effect otherwise: with the
        default initialization the fit is deterministic. Pass an int for
        reproducible results across multiple function calls.
   
    verbose: int,  default=0
        The verbosity level.

    shuffle: bool, default=False
        Visit the components in a random order, redrawn at every sweep of
        every mode, instead of in their fixed order.

    Returns
    -------
    B : List of NDAarrays
        Solution to the non-negative least squares problem.

    n_iter : int
        The number of iterations done by the algorithm.

    scaled_violation : float
        The violation at convergence.

    relative_error: float
        The relative error at convergence.

    References
    ----------
    .. [1] :doi:`"Fast local algorithms for large scale nonnegative matrix and tensor
    factorizations" <10.1587/transfun.E92.A.708>`
    Cichocki, Andrzej, and P. H. A. N. Anh-Huy. IEICE transactions on fundamentals
    of electronics, communications and computer sciences 92.3: 708-721, 2009.
    """
    n_dims = X.ndim

    if np.isnan(X).any():
        # Minimize over the observed entries rather than imputing.
        return _fit_weighted_coordinate_descent(
            X, B, update, l1_reg, l2_reg, tol, max_iter, random_state, verbose,
            shuffle=shuffle,
        )
    
    #  so b arrays are in C order in memory
    B = [check_array(b, order="C") for b in B]
    
    # Normalize components prior to updating loop
    n_components = B[0].shape[1]

    avg = (np.nanmean(X) / n_components) ** (1 / X.ndim)
    
    for dim in range(n_dims-1):
        temp = np.maximum(np.mean(B[dim], axis=0), EPSILON) / avg
        B[dim] /= temp    
        B[-1] *= temp
    
    B[-1] *= np.mean(X) / max(np.mean(_generate_tensor(B)), EPSILON)
    # Draws the order of the components at each sweep when shuffle is set.
    rng = check_random_state(random_state)

    # Note: it is very important to ensure that all entries in B[dim].T @ B[dim] are >= EPSILON 
    # to prevent the situation where the dot product yields some zero entries in some dimension,
    # which would cancel the corresponding buffer entries due to chained multiplication.

    HHt_buffer = reduce(
        lambda x, y: np.maximum(x * y, EPSILON),
        [B[dim].T @ B[dim] for dim in range(n_dims)]
    )
    

    # A penalty on some modes only is escaped through the scale of the others
    # unless that scale is pinned, and the projected gradient then no longer
    # vanishes at the solution, so the change of the factors is monitored.
    anchor, free = _scale_anchor(l1_reg, l2_reg, update)

    for n_iter in range(1, max_iter+1):
        violation = 0
        if anchor is not None:
            B_prev = [b.copy() for b in B]
        for dim in range(n_dims):
            if update[dim]:
                if n_dims > 2:
                    indices = [dim] + [i for i in range(n_dims) if i != dim]
                    X_moved = np.moveaxis(X, source=indices, destination=list(range(n_dims)))
                    X_dim = np.reshape(X_moved, (X.shape[dim], -1))
                    indices = [i for i in range(n_dims) if i != dim]
                    XHt = safe_sparse_dot(X_dim, reduce(khatri_rao, [B[i] for i in indices]))
                else:
                    if dim==0:
                        X_dim = X
                        XHt = safe_sparse_dot(X_dim, B[1])
                    else:
                        X_dim = X.T
                        XHt = safe_sparse_dot(X_dim, B[0])

                HHt = HHt_buffer / np.maximum(B[dim].T @ B[dim], EPSILON)

                # HHt is copied if l2_reg[dim] != 0.0 since it may be modified by __update_coordinate_descent
                HHt_copy = HHt.copy() if l2_reg[dim] != 0.0 else HHt
                violation += _my_update_coordinate_descent(
                    X_dim, B[dim], XHt, HHt_copy, l1_reg[dim], l2_reg[dim], shuffle, rng
                )
                np.copyto(HHt_buffer, HHt * np.maximum(B[dim].T @ B[dim], EPSILON))
                if dim in free:
                    # After the buffer is refreshed: the pair of rescalings
                    # leaves the product of the Grams as it is.
                    _pin_scale(B, dim, anchor, avg)

                # Alternative update using unmodified sklearn update is possible but sub-optimal
                # indices = [i for i in range(n_dims) if i != dim]
                # Ht = reduce(
                #     khatri_rao, 
                #     [B[i] for i in indices]
                # )
                # violation += _update_coordinate_descent(
                #     X_dim, B[dim], Ht, l1_reg[dim], l2_reg[dim], shuffle, rng
                # )

        if anchor is not None:
            violation = _factor_change(B, B_prev)
        if n_iter == 1:
            violation_init = violation

        if violation_init == 0:
            break

        scaled_violation = violation / violation_init
        if verbose == 2:
            print(f"#{n_iter} violation: {scaled_violation}")
        if scaled_violation <= tol:
            if verbose == 2:
                print(f"Converged at iteration {n_iter + 1}.")
            break
        elif n_iter == max_iter and tol > 0:
            warnings.warn(
                (
                    f"Maximum number of iterations {max_iter} reached."
                    " Increase it to improve convergence."
                ),
                ConvergenceWarning,
            )

    # Calculate relative norm of residual tensor
    X_hat = _generate_tensor(B)
    E = X - X_hat
    relative_error = norm(E) / max(norm(X), EPSILON)
    return (B, n_iter, scaled_violation, relative_error)
