"""Target Polish: outlier-resistant factorization.

Rather than modify the loss, Target Polish modifies the *target*. A weight
``D`` in [0, 1] is derived from the current residual, and the data is pulled
toward its mean where the residual is large::

    DX = avg * (1 - D) + D * X

Ordinary fast-HALS then runs against ``DX``, so the Cython kernel is used
unchanged. Weights are computed against the real ``X``, never against ``DX``.

The polished fit is a *detector*, not an estimate: its factors are discarded,
its final weights are thresholded into a binary mask, and the data is refitted
through that mask from a fresh start.

A complete solver in its own right, deliberately duplicating the HALS loop of
``_fit_coordinate_descent`` rather than threading a flag through it.

Reachable from ``EnAInem`` as ``robust=True``. The public path refuses
tensors: the code handles any number of modes, but none has been tested.

Design decisions and the measurements behind them:
experiments/robust_polish/DECISIONS.md. Experiments: METHODS.md beside it.

Fogel, Paul, Geissler, Christophe, and Luta, George. "The Target Polish: A New
Approach to Outlier-Resistant Non-Negative Matrix and Tensor Factorization".
arXiv:2507.10484 [cs.LG], 2025. https://arxiv.org/abs/2507.10484
"""

from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray

from ._common import (
    EPSILON,
    ConvergenceWarning,
    norm,
    _factor_change,
    _generate_tensor,
    _pin_scale,
    _scale_anchor,
)
from ._hals import _my_update_coordinate_descent
from ._init import _initialize_ntf
from ._weighted import _fit_weighted_coordinate_descent

# Solver iterations between target refreshes on the missing-value path.
_MASKED_INNER = 40

# Tolerance for the refit, independent of the caller's. Measured over 20
# replicates: 1e-6 to 1e-4 costs nothing and saves a third of the iterations,
# while 1e-3 and looser break the restart comparison before they degrade any
# single fit -- under-converged candidates get ranked on noise.
_REFIT_TOL = 1e-4


def _cim_weights(X: NDArray, B: list) -> NDArray:
    """Correntropy weights in [0, 1], large where the fit is good.

    ``exp(-E^2/sigma^2)`` redescends, so a grossly outlying entry gets a
    weight of order 1e-31 rather than merely a small one -- which is what
    makes the weights thresholdable into a mask.

    ``sigma^2`` is the mean squared residual over entries where the data is
    nonzero. The outliers inflate it, which is deliberate: these residuals are
    heteroscedastic and a tight robust scale reads honest spread as
    contamination. Restricting it to nonzero entries matters only on sparse
    data, where including the structural zeros collapses the mean.

    ``nan*`` throughout, so a missing entry contributes to no global quantity.
    """

    residual = X - _generate_tensor(B)
    squared = np.square(np.nan_to_num(residual))

    live = np.isfinite(residual) & (np.nan_to_num(X) != 0)
    if not live.any():                      # all-zero input: nothing to scale by
        live = np.isfinite(residual)
    scale = np.mean(squared[live]) if live.any() else EPSILON
    return np.exp(-squared / max(scale, EPSILON))


def _fit_polished_coordinate_descent(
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
    return_weights: bool = False,
    n_restarts: int = 1,
    shuffle: bool = False,
) -> Tuple[list[NDArray], int, float, float]:
    """Outlier-resistant fast-HALS.

    Signature and return value match ``_fit_coordinate_descent``, with the
    polish settings added. Missing values are supported and are never
    candidates for the mask: the polished target keeps NaN wherever the data
    does, so nothing is invented for an entry that was never measured.

    Parameters
    ----------
    return_mask: bool, default=False
        Append ``keep`` to the return: True where an entry was used, False
        where it was rejected or missing.

    n_restarts: int, default=1
        Refits to run, keeping the one with the lowest objective over the kept
        entries. Every restart shares one mask, so that comparison is over a
        single entry set and is valid; comparing fits across different masks
        is not, since discarding more always fits the remainder better. The
        first start is the deterministic one; the rest are random.

    return_weights: bool, default=False
        Append ``keep``, ``D`` and ``B_stage1``. ``D`` is the detector's final
        weight field, ``exp(-E^2/scale)``, and is the way to recover the
        residuals it saw without re-running it: ``-log(D)`` is ``E^2/scale``,
        so ratios between entries are free of the scale. ``B_stage1`` is the
        detector's own factors, before the refit replaced them -- note that
        the returned ``B`` is the refit's, not the detector's. Diagnostic
        only; takes precedence over ``return_mask``.

    Returns
    -------
    B, n_iter, scaled_violation, relative_error
        and ``keep`` with ``return_mask``, or ``keep, D, B_stage1`` with
        ``return_weights``.

    References
    ----------
    .. [1] :doi:`"The Target Polish: A New Approach to Outlier-Resistant
    Non-Negative Matrix and Tensor Factorization"
    https://arxiv.org/abs/2507.10484`
    Fogel, Paul, Geissler, Christophe, and Luta, George. arXiv, Computer
    Science, Machine Learning, 2025.
    """
    import warnings
    from functools import reduce

    from sklearn.utils import check_array, check_random_state
    from sklearn.utils.extmath import safe_sparse_dot
    from scipy.linalg import khatri_rao


    observed = ~np.isnan(X)
    complete = bool(observed.all())

    n_dims = X.ndim
    B = [check_array(b, order="C") for b in B]
    n_components = B[0].shape[1]
    rng = check_random_state(random_state)

    # Stage 1 is a detector and must not start from an SVD of the data it is
    # meant to screen: the caller's B comes from the estimator's `init`, whose
    # default is nndsvd of the *corrupted* matrix. Random here, nndsvd for the
    # refit below, where the flagged entries are already masked out. Modes the
    # caller holds fixed are left alone.
    B = [
        rng.random_sample(b.shape).astype(b.dtype) + 0.1 if upd else b
        for b, upd in zip(B, update)
    ]

    # Normalize components prior to the updating loop.
    avg_component = (np.nanmean(X) / n_components) ** (1 / n_dims)
    for dim in range(n_dims - 1):
        temp = np.maximum(np.mean(B[dim], axis=0), EPSILON) / avg_component
        B[dim] /= temp
        B[-1] *= temp
    B[-1] *= np.nanmean(X) / max(np.mean(_generate_tensor(B)), EPSILON)

    HHt_buffer = reduce(
        lambda x, y: np.maximum(x * y, EPSILON),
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

    # Scale pinned on unpenalized modes when only some are penalized, as in
    # _fit_coordinate_descent.
    anchor, free = _scale_anchor(l1_reg, l2_reg, update)

    for n_iter in range(1, (max_iter if complete else 0) + 1):
        violation = 0
        if anchor is not None:
            B_prev = [b.copy() for b in B]

        B_strided = [B[dim][strided[dim]] for dim in range(n_dims)]
        D_strided = _cim_weights(X[strided], B_strided)
        DX_strided = avg * (1 - D_strided) + D_strided * X[strided]
        target_change = norm(DX_strided - DX_0_strided) / max(
            norm(DX_0_strided), EPSILON
        )
        if target_change > target_polish_threshold:
            DX_0_strided = DX_strided.copy()
            D = _cim_weights(X, B)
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

            HHt = HHt_buffer / np.maximum(B[dim].T @ B[dim], EPSILON)
            # HHt is copied when l2_reg is non-zero, since the update modifies it.
            HHt_copy = HHt.copy() if l2_reg[dim] != 0.0 else HHt
            violation += _my_update_coordinate_descent(
                X_dim, B[dim], XHt, HHt_copy, l1_reg[dim], l2_reg[dim], shuffle, rng
            )
            np.copyto(HHt_buffer, HHt * np.maximum(B[dim].T @ B[dim], EPSILON))
            if dim in free:
                _pin_scale(B, dim, anchor, avg_component)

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
            shuffle=shuffle,
        )
    else:
        D = _cim_weights(X, B)

    B_stage1 = [b.copy() for b in B]
    keep = _mask_from_weights(D, observed, n_components, target_polish_tau)

    # Cold. The flagged entries go in as NaN, which _initialize_ntf mean-fills
    # before the SVD; zeros would assert that an outlier's true value is zero.
    # The refit sees the same NaNs, so start and solver agree on what is
    # missing.
    masked = np.where(keep, X, np.nan)
    rng_restart = check_random_state(random_state)
    best = None
    for start in range(max(1, n_restarts)):
        if start == 0:
            cold = _initialize_ntf(masked, n_components, None, "nndsvd", False,
                                   random_state)
        else:
            cold = [
                rng_restart.random_sample(b.shape).astype(b.dtype) + 0.1
                if upd else b.copy()
                for b, upd in zip(B_stage1, update)
            ]
        cand, n_it, viol, _ = _fit_weighted_coordinate_descent(
            masked, cold, update, l1_reg, l2_reg, _REFIT_TOL, max_iter,
            random_state, verbose, shuffle=shuffle,
        )
        # One mask for every restart, so the objective is over one entry set
        # and the comparison between them is valid.
        obj = norm(X[keep] - _generate_tensor(cand)[keep])
        if best is None or obj < best[0]:
            best = (obj, cand, n_it, viol)
    _, B, n_iter_refit, scaled_violation = best

    _zero_dead_lines(B, keep)

    fitted = _generate_tensor(B)
    # Over the entries the fit actually used, not every observed entry: the
    # outliers are observed, and the model refuses to reproduce them by design,
    # so scoring against them returns ~0.99 however well the fit went.
    relative_error = norm(X[keep] - fitted[keep]) / max(norm(X[keep]), EPSILON)
    if return_weights:
        return (B, max(n_iter, n_iter_refit), scaled_violation, relative_error,
                keep, D, B_stage1)
    if return_mask:
        return (B, max(n_iter, n_iter_refit), scaled_violation, relative_error,
                keep)
    return (B, max(n_iter, n_iter_refit), scaled_violation, relative_error)


def _mask_from_weights(D, observed, n_components, tau):
    """Keep the entries whose weight clears the threshold.

    The whole of the mask. An identifiability floor that restored entries to
    deficient lines was removed once it became unreachable; a weight rule that
    is not a bare threshold would need it back. ``n_components`` is kept for
    callers and unused. See DECISIONS.md.
    """
    return (D >= tau) & observed


def _zero_dead_lines(B, keep):
    """Zero the loadings of any line the mask emptied, in place.

    A rejected line has no data left to update its loadings from, so they
    would keep whatever the initializer gave them, which looks like an
    estimate and is not. A dead line's loadings enter only its own
    reconstruction, so this cannot disturb any other entry.

    After the refit, never to its start: zeroing the start changes the
    trajectory.
    """
    for mode in range(len(B)):
        others = tuple(d for d in range(keep.ndim) if d != mode)
        dead = ~keep.any(axis=others)
        if dead.any():
            B[mode][dead] = 0.0


def _polished_weights_masked(X, B, observed, update, l1_reg, l2_reg,
                             random_state, max_iter, shuffle=False):
    """Stage 1 for data that has missing entries of its own.

    Separate from the complete-data loop above for the reason the module
    docstring gives: one copy of a loop is cheaper than a flag threaded
    through both. Three differences. The global quantities use ``nan*``;
    the polished target keeps NaN wherever ``X`` does, so nothing is invented
    for an entry that was never measured; and the inner solver is the
    missing-value fast-HALS rather than the plain one, which costs 1.35x to
    2.15x on complete data and is why this path is not used there.
    """
    avg = np.nanmean(X)
    X0 = np.nan_to_num(X)
    refreshes = max(1, max_iter // _MASKED_INNER)
    for _ in range(refreshes):
        D = _cim_weights(X, B)
        target = np.where(observed, avg * (1 - D) + D * X0, np.nan)
        B = _fit_weighted_coordinate_descent(
            target, B, update, l1_reg, l2_reg, 0.0, _MASKED_INNER,
            random_state, 0, shuffle=shuffle,
        )[0]
    return B, _cim_weights(X, B)
