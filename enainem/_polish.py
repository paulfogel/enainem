"""Target Polish: outlier-resistant factorization.

Rather than modify the loss, Target Polish modifies the *target*. A weight
``D`` in [0, 1] is derived from the current residual by a robust loss, and the
data is pulled toward its mean where the residual is large::

    DX = avg * (1 - D) + D * X

Ordinary fast-HALS then runs against ``DX``. An outlying entry is softened
rather than down-weighted inside the solver, so the fast Cython kernel is used
unchanged. The polished target is refreshed only when it has moved by more
than ``target_polish_threshold``, and that test is made on a strided subsample
to keep it cheap.

The polished fit is a *detector*, not an estimate: its factors are discarded.
On column-corrupted data its own NRMSE is 8.39, worse than not fitting at all,
while its residual ranking is perfect. Its final weights are thresholded into a
binary mask and the data is refitted through that mask by the missing-value
solver, from a FRESH random start. Once the weights are binary the
Khatri-Rao separation survives (appendix C.3), so no weighted multiplicative
refit is needed. Reusing the detector's factors instead of starting cold costs
a factor of 30 on the first round; see METHODS.md in experiments/robust_polish.

Isolation
---------
This is a complete solver in its own right, deliberately duplicating the HALS
loop of ``_fit_coordinate_descent`` instead of threading a flag through it. In
version 1.x the two were interleaved and neither was easy to read. The cost of
separation is one copy of a loop; the benefit is that the ordinary path has no
polish code in it at all, and this file can be changed without touching it.

Status
------
Reachable from ``EnAInem`` as ``robust=True`` since 2.2.0, and still callable
directly. The public path refuses tensors: the code here handles any number of
modes, but no tensor has been tested, and the evidence behind this solver is
synthetic matrices only (experiments/robust_polish/METHODS.md).

Until 2.2.0 this offered three robust losses and ended in a weighted
multiplicative refit against the true data. CIM is now the only loss and the
refit is a masked fast-HALS from a cold start; the retired losses and the
retired refit are reproduced under experiments/robust_polish so the findings
that removed them can be re-run.

Reference
---------
Fogel et al., "The Target Polish: a new approach to outlier-resistant
non-negative matrix and tensor factorization".
"""

from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray

# Weight below which a deficient line's entry is not worth restoring: a line
# that is corrupt throughout stays empty instead of taking outliers back.
_MIN_RESTORE_WEIGHT = 1e-3
# Solver iterations between target refreshes on the missing-value path.
_MASKED_INNER = 40


def cim_weights(X: NDArray, B: list) -> NDArray:
    """Correntropy weights in [0, 1] from the current residual, large where the
    fit is good.

    ``exp(-E^2 / sigma^2)`` redescends: a grossly outlying entry gets a weight
    of order 1e-31 rather than merely a small one, which is what lets the
    weights be thresholded into a mask at all. Huber's ``c/|E|`` never
    approaches zero and leaves no gap to threshold in; both it and the
    column-wise L21 were measured and retired (see experiments/robust_polish).

    ``sigma^2`` is ``nanmean(E^2)``, which the outliers themselves inflate.
    That is deliberate: these residuals are heteroscedastic, so a tight robust
    scale reads honest spread as contamination -- a MAD scale drops 978 of
    2,960 clean entries on scattered corruption. The scale wants to be
    generous, and being contaminated is a cheap way to be generous.

    ``nan*`` throughout, so a missing entry contributes to no global quantity.
    On complete data this is identical to the plain form.
    """
    from .core import EPSILON, _generate_tensor

    residual = X - _generate_tensor(B)
    return np.exp(
        -np.square(np.nan_to_num(residual))
        / max(np.nanmean(np.square(residual)), EPSILON)
    )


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
    target_polish_fraction: float = 1e-3,
    target_polish_threshold: float = 0.05,
    target_polish_tau: float = 1e-2,
    return_mask: bool = False,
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

    from ._weighted import fit_weighted_coordinate_descent
    from .core import (
        EPSILON,
        ConvergenceWarning,
        _ensure_minimum,
        _generate_tensor,
        _my_update_coordinate_descent,
        norm,
    )

    observed = ~np.isnan(X)
    complete = bool(observed.all())

    n_dims = X.ndim
    B = [check_array(b, order="C") for b in B]
    n_components = B[0].shape[1]
    rng = check_random_state(random_state)
    shuffle = False

    # Normalize components prior to the updating loop.
    avg_component = (np.nanmean(X) / n_components) ** (1 / n_dims)
    for dim in range(n_dims - 1):
        temp = _ensure_minimum(np.mean(B[dim], axis=0), EPSILON) / avg_component
        B[dim] /= temp
        B[-1] *= temp
    B[-1] *= np.nanmean(X) / max(np.mean(_generate_tensor(B)), EPSILON)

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
    n_iter = 0

    for n_iter in range(1, (max_iter if complete else 0) + 1):
        violation = 0

        B_strided = [B[dim][strided[dim]] for dim in range(n_dims)]
        D_strided = cim_weights(X[strided], B_strided)
        DX_strided = avg * (1 - D_strided) + D_strided * X[strided]
        target_change = norm(DX_strided - DX_0_strided) / max(
            norm(DX_0_strided), EPSILON
        )
        if target_change > target_polish_threshold:
            DX_0_strided = DX_strided.copy()
            D = cim_weights(X, B)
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
    # The polished fit was a detector.  Keep its ranking, discard its factors.
    # ------------------------------------------------------------------
    if not complete:
        B, D = _polished_weights_masked(
            X, B, observed, update, l1_reg, l2_reg, random_state, max_iter,
        )
    else:
        D = cim_weights(X, B)

    keep = _mask_from_weights(D, observed, n_components, target_polish_tau)

    rng_cold = check_random_state(random_state)
    cold = [
        rng_cold.random_sample(b.shape).astype(b.dtype) + 0.1 for b in B
    ]
    B, n_iter_refit, scaled_violation, _ = fit_weighted_coordinate_descent(
        np.where(keep, X, np.nan), cold, update, l1_reg, l2_reg,
        tol, max_iter, random_state, verbose,
    )

    fitted = _generate_tensor(B)
    # Over the entries the fit actually used, not every observed entry: the
    # outliers are observed, and the model refuses to reproduce them by design,
    # so scoring against them returns ~0.99 however well the fit went.
    relative_error = norm(X[keep] - fitted[keep]) / max(norm(X[keep]), EPSILON)
    if return_mask:
        return (B, max(n_iter, n_iter_refit), scaled_violation, relative_error,
                keep)
    return (B, max(n_iter, n_iter_refit), scaled_violation, relative_error)


def _mask_from_weights(D, observed, n_components, tau):
    """Threshold the weights, then keep every line identifiable.

    A row or column with fewer than ``n_components`` surviving entries cannot
    determine its ``n_components`` factor values, so a deficient line gets its
    best-weighted entries restored -- but only those still above
    ``_MIN_RESTORE_WEIGHT``, so a line that is corrupt throughout stays empty
    rather than having outliers pushed back into it.

    The floor is capped at half of what was *measured* in the line, not half
    its length: uncapped, ``2 * n_components`` exceeds the line at high rank,
    every line is permanently deficient and the guard restores everything.

    One pass over each axis is enough -- restoration only ever adds entries, so
    fixing one axis cannot push the other back below its floor.
    """
    import numpy as np

    # tau has about one order of magnitude of room, not thirty.  Above 1e-2 the
    # threshold starts condemning honest data once nothing has inflated the
    # scale: on clean data tau=0.5 trims 416 of 3,000 entries and costs a factor
    # of two, tau=1e-2 trims 82.  Below 1e-2 column corruption is missed
    # entirely -- a corrupted column is partly accommodated by the model, so its
    # weights land near 1e-3 rather than the 1e-31 of a scattered outlier.
    keep = (D >= tau) & observed
    for axis in range(keep.ndim):
        moved_keep = np.moveaxis(keep, axis, 0)
        moved_D = np.moveaxis(D, axis, 0)
        moved_obs = np.moveaxis(observed, axis, 0)
        flat_keep = moved_keep.reshape(moved_keep.shape[0], -1)
        flat_D = moved_D.reshape(moved_D.shape[0], -1)
        flat_obs = moved_obs.reshape(moved_obs.shape[0], -1)
        # lines run across the remaining axes, so iterate the other way round
        for k in range(flat_keep.shape[1]):
            line_keep = flat_keep[:, k]
            floor = min(2 * n_components, int(flat_obs[:, k].sum()) // 2)
            if line_keep.sum() >= floor:
                continue
            line_D = flat_D[:, k]
            for idx in np.argsort(-line_D):
                if line_keep.sum() >= floor or line_D[idx] < _MIN_RESTORE_WEIGHT:
                    break
                if flat_obs[idx, k]:
                    line_keep[idx] = True
    return keep


def _polished_weights_masked(X, B, observed, update, l1_reg, l2_reg,
                             random_state, max_iter):
    """Stage 1 for data that has missing entries of its own.

    Separate from the complete-data loop above for the reason the module
    docstring gives: one copy of a loop is cheaper than a flag threaded
    through both. Three differences. The global quantities use ``nan*``;
    the polished target keeps NaN wherever ``X`` does, so nothing is invented
    for an entry that was never measured; and the inner solver is the
    missing-value fast-HALS rather than the plain one, which costs 1.35x to
    2.15x on complete data and is why this path is not used there.
    """
    from ._weighted import fit_weighted_coordinate_descent

    avg = np.nanmean(X)
    X0 = np.nan_to_num(X)
    refreshes = max(1, max_iter // _MASKED_INNER)
    for _ in range(refreshes):
        D = cim_weights(X, B)
        target = np.where(observed, avg * (1 - D) + D * X0, np.nan)
        B = fit_weighted_coordinate_descent(
            target, B, update, l1_reg, l2_reg, 0.0, _MASKED_INNER,
            random_state, 0,
        )[0]
    return B, cim_weights(X, B)
