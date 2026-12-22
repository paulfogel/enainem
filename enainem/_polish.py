"""Target Polish: outlier-resistant factorization.

Rather than modify the loss, Target Polish modifies the *target*. A weight
``D`` in [0, 1] is derived from the current residual by a robust loss, and the
data is pulled toward its mean where the residual is large::

    DX = avg * (1 - D) + D * X

Ordinary fast-HALS then runs against ``DX``. An outlying entry is softened
rather than down-weighted inside the solver, so the fast Cython kernel is used
unchanged. The polished target is refreshed only when it has moved by more
than ``target_polish_threshold``, and that test is made on a strided subsample
to keep it cheap. A second stage then refits against the true ``X`` under
weighted multiplicative rules, with the final weights held fixed.

Isolation
---------
This is a complete solver in its own right, deliberately duplicating the HALS
loop of ``_fit_coordinate_descent`` instead of threading a flag through it. In
version 1.x the two were interleaved and neither was easy to read. The cost of
separation is one copy of a loop; the benefit is that the ordinary path has no
polish code in it at all, and this file can be changed without touching it.

Status
------
Not reachable from ``EnAInem``: it is not wired to a constructor parameter in
2.0.0 and is called directly, by its tests and by anyone developing it. It is
exercised on every CI run so that it cannot rot unnoticed, which is what
happened to it and to the random-completions path under 1.x. Wiring it to the
estimator is a small change once its behavior has been validated against the
Target Polish write-up.

Reference
---------
Fogel et al., "The Target Polish: a new approach to outlier-resistant
non-negative matrix and tensor factorization".
"""

from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray

ROBUST_LOSSES = ("CIM", "Huber", "L1", "L21")


def robust_weights(X: NDArray, B: list, loss: str = "CIM") -> NDArray:
    """Weights in [0, 1] from the current residual, large where the fit is good.

    ``CIM`` (correntropy) and ``Huber`` apply elementwise and work for any
    number of modes. ``L1`` is elementwise but rescaled globally. ``L21``
    weights whole columns and assumes a matrix.
    """
    from .core import EPSILON, _generate_tensor

    if loss not in ROBUST_LOSSES:
        raise ValueError(f"loss must be one of {ROBUST_LOSSES}, got {loss!r}")
    residual = X - _generate_tensor(B)

    if loss == "CIM":
        E_square = np.square(residual)
        twice_sigma_square = np.mean(E_square)
        return np.exp(-E_square / max(twice_sigma_square, EPSILON))

    if loss == "Huber":
        abs_E = np.abs(residual)
        abs_E[abs_E < EPSILON] = EPSILON
        c = np.median(abs_E)
        return np.where(abs_E < c, 1, c / abs_E)

    if loss == "L1":
        # eps cannot be as small as the float32 epsilon here.
        eps = X.var() / B[0].shape[1]
        D = 1 / (np.abs(residual) + eps ** 2)
        return D / D.max()

    # L21: one weight per column, so a matrix only.
    if X.ndim != 2:
        raise ValueError("the L21 loss applies to matrices, not to tensors")
    D = 1 / np.sqrt(np.maximum(np.sum(np.square(residual), axis=0), EPSILON))
    return np.repeat(D[np.newaxis, :], X.shape[0], axis=0) / D.max()


def fit_polished_coordinate_descent(
    X: NDArray,
    B: list[NDArray],
    update: list[bool],
    l1_reg: NDArray,
    l2_reg: NDArray,
    tol: float,
    max_iter: int,
    random_state: Union[int, None],
    verbose: int,
    target_polish: str = "CIM",
    target_polish_fraction: float = 1e-3,
    target_polish_threshold: float = 0.05,
) -> Tuple[list[NDArray], int, float, float]:
    """Outlier-resistant fast-HALS.

    Signature and return value match ``_fit_coordinate_descent``, with the
    three polish settings added. Missing values are not supported: polishing
    pulls the target toward its mean, which has no meaning for an entry that
    was never measured.

    Returns
    -------
    B, n_iter, scaled_violation, relative_error
    """
    import warnings
    from functools import reduce

    from sklearn.utils import check_array, check_random_state
    from sklearn.utils.extmath import safe_sparse_dot
    from scipy.linalg import khatri_rao

    from .core import (
        EPSILON,
        ConvergenceWarning,
        _ensure_minimum,
        _generate_tensor,
        _my_update_coordinate_descent,
        norm,
    )

    if np.isnan(X).any():
        raise ValueError("Target Polish does not support missing values in X.")

    n_dims = X.ndim
    B = [check_array(b, order="C") for b in B]
    n_components = B[0].shape[1]
    rng = check_random_state(random_state)
    shuffle = False

    # Normalize components prior to the updating loop.
    avg_component = (np.mean(X) / n_components) ** (1 / n_dims)
    for dim in range(n_dims - 1):
        temp = _ensure_minimum(np.mean(B[dim], axis=0), EPSILON) / avg_component
        B[dim] /= temp
        B[-1] *= temp
    B[-1] *= np.mean(X) / max(np.mean(_generate_tensor(B)), EPSILON)

    HHt_buffer = reduce(
        lambda x, y: _ensure_minimum(x * y, EPSILON),
        [B[dim].T @ B[dim] for dim in range(n_dims)],
    )

    # ------------------------------------------------------------------
    # Stage 1: HALS against a polished target
    # ------------------------------------------------------------------
    avg = np.mean(X)
    # Test the target change on roughly X.size * fraction entries, to save time.
    step_size = int(np.ceil((X.size * target_polish_fraction) ** (1 / n_dims)))
    strided = tuple(slice(None, None, step_size) for _ in range(n_dims))

    DX = X.copy()
    DX_0_strided = DX[strided].copy()
    violation_init = None
    scaled_violation = 0.0

    for n_iter in range(1, max_iter + 1):
        violation = 0

        B_strided = [B[dim][strided[dim]] for dim in range(n_dims)]
        D_strided = robust_weights(X[strided], B_strided, loss=target_polish)
        DX_strided = avg * (1 - D_strided) + D_strided * X[strided]
        target_change = norm(DX_strided - DX_0_strided) / max(
            norm(DX_0_strided), EPSILON
        )
        if target_change > target_polish_threshold:
            DX_0_strided = DX_strided.copy()
            D = robust_weights(X, B, loss=target_polish)
            DX = avg * (1 - D) + D * X

        for dim in range(n_dims):
            if not update[dim]:
                continue
            if n_dims > 2:
                indices = [dim] + [i for i in range(n_dims) if i != dim]
                X_moved = np.moveaxis(DX, source=indices, destination=list(range(n_dims)))
                X_dim = np.reshape(X_moved, (X.shape[dim], -1))
                rest = [i for i in range(n_dims) if i != dim]
                XHt = safe_sparse_dot(X_dim, reduce(khatri_rao, [B[i] for i in rest]))
            elif dim == 0:
                X_dim = DX
                XHt = safe_sparse_dot(X_dim, B[1])
            else:
                X_dim = DX.T
                XHt = safe_sparse_dot(X_dim, B[0])

            HHt = HHt_buffer / _ensure_minimum(B[dim].T @ B[dim], EPSILON)
            # HHt is copied when l2_reg is non-zero, since the update modifies it.
            HHt_copy = HHt.copy() if l2_reg[dim] != 0.0 else HHt
            violation += _my_update_coordinate_descent(
                X_dim, B[dim], XHt, HHt_copy, l1_reg[dim], l2_reg[dim], shuffle, rng
            )
            np.copyto(HHt_buffer, HHt * _ensure_minimum(B[dim].T @ B[dim], EPSILON))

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
        if n_iter == max_iter and tol > 0:
            warnings.warn(
                f"Maximum number of iterations {max_iter} reached."
                " Increase it to improve convergence.",
                ConvergenceWarning,
            )

    # ------------------------------------------------------------------
    # Stage 2: refit against the true X, weights held fixed
    # ------------------------------------------------------------------
    D = robust_weights(X, B, loss=target_polish)
    error_strided = [None, None]

    for n_iter_refit in range(1, max_iter + 1):
        for dim in range(n_dims):
            if not update[dim]:
                continue
            if n_dims > 2:
                indices = [dim] + [i for i in range(n_dims) if i != dim]
                X_dim = np.reshape(
                    np.moveaxis(X, source=indices, destination=list(range(n_dims))),
                    (X.shape[dim], -1),
                )
                D_dim = np.reshape(
                    np.moveaxis(D, source=indices, destination=list(range(n_dims))),
                    (X.shape[dim], -1),
                )
                Ht = reduce(khatri_rao, [B[i] for i in indices[1:]])
            else:
                X_dim = X if dim == 0 else X.T
                D_dim = D if dim == 0 else D.T
                Ht = B[(dim + 1) % 2]

            H = Ht.T
            denominator = _ensure_minimum((D_dim * (B[dim] @ H)) @ Ht, EPSILON)
            B[dim] = B[dim] * ((D_dim * X_dim) @ Ht) / denominator

        # Assess the error change on the same strided subsample.
        error_strided[-2] = error_strided[-1]
        B_strided = [B[dim][strided[dim]] for dim in range(n_dims)]
        error_strided[-1] = norm(X[strided] - _generate_tensor(B_strided))
        if n_iter_refit == 1:
            relative_error_strided = np.inf
        else:
            relative_error_strided = np.abs(
                error_strided[-1] - error_strided[-2]
            ) / max(error_strided[-2], EPSILON)

        if verbose == 2:
            print(f"#{n_iter_refit} relative error (strided): {relative_error_strided}")
        if relative_error_strided <= tol:
            if verbose == 2:
                print(f"Converged at iteration {n_iter_refit + 1}.")
            break
        if n_iter_refit == max_iter and tol > 0:
            warnings.warn(
                f"Maximum number of iterations {max_iter} reached."
                " Increase it to improve convergence.",
                ConvergenceWarning,
            )

    relative_error = norm(X - _generate_tensor(B)) / max(norm(X), EPSILON)
    return (B, n_iter, scaled_violation, relative_error)
