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

Reachable from ``EnAInem`` as ``robust=True``. Matrices go through
``_fit_polished_coordinate_descent``; tensors through
``_fit_verified_polished``, which checks the fit on held-out entries.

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
    DivergedFitError,
    UnverifiedFitError,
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

# Adaptive threshold: multiples of the caller's `target_polish_tau`, so the
# mask can only grow along the ladder.
_TAU_LADDER = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0)

# A fiber counts as concentrated at this masked fraction.
_CONCENTRATED = 0.90

# A rung is accepted only if its count of concentrated fibers is this unlikely
# under scattered flagging. Without it the rule climbs on clean data as soon
# as one mode is short.
_CHANCE = 0.01

# Fibers with fewer observed entries are not counted: a line that short is
# wholly flagged too easily for its masking to say anything.
_MIN_FIBER = 10

# A concentrated fiber is flagged whole when concentration is beyond chance:
# the few entries left in it are outliers the threshold missed, and they
# leave its loadings determined by contamination alone.
_COMPLETE_LINES = True

# Caps on the climb: weights live in (0, 1], so a threshold near 1 masks
# almost everything.
_TAU_CEILING = 0.5
_MAX_MASKED = 0.5

# A refit whose reconstruction peaks above this multiple of the largest
# observed value has run away. A different start is the only cure, so the
# solver takes up to this many more before refusing.
_DIVERGENCE_FACTOR = 10.0
_DIVERGENCE_RETRIES = 8

# With a cut, the fit runs on all but a share of the observed entries (this
# one unless the caller gives another) and is refused when its relative error
# on the hidden ones exceeds the cut on each of this many random draws.
# `_HOLDOUT_CUT` is the cut of the experiments; the estimator has no default.
_HOLDOUT = 0.10
_HOLDOUT_CUT = 0.05
_SPLITS = 2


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
    target_polish_tau: Union[float, None] = None,
    adaptive_tau: bool = True,
    return_mask: bool = False,
    return_weights: bool = False,
    n_restarts: int = 1,
    shuffle: bool = False,
    info: Union[dict, None] = None,
    refit_init: str = "nndsvd",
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

    info: dict, optional
        Filled with ``tau`` (the threshold used) and ``n_refits``.

    Raises
    ------
    DivergedFitError
        When every refit runs away from the data.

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

    # Stage 1 is a detector. An SVD of the data is shaped by the outliers it
    # is meant to find, so it always starts at random, whatever `init` says.
    # The second stage, on the data without the flagged entries, starts as
    # `refit_init` (the estimator's `init`) asks. Modes the caller holds fixed
    # are left alone.
    if target_polish_tau is None:           # see EnAInem.target_polish_tau
        target_polish_tau = 0.1 if X.ndim == 2 else 0.01
    B_caller = B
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
    if adaptive_tau:
        keep, tau_used = _adaptive_mask(D, observed, n_components, target_polish_tau)
    else:
        keep = _mask_from_weights(D, observed, n_components, target_polish_tau)
        tau_used = target_polish_tau

    # Cold. The flagged entries go in as NaN, which _initialize_ntf mean-fills
    # before the SVD; zeros would assert that an outlier's true value is zero.
    masked = np.where(keep, X, np.nan)
    rng_restart = check_random_state(random_state)
    finite = np.isfinite(X)
    x_max = float(np.max(X[finite])) if finite.any() else 0.0
    best, best_obj = None, np.inf
    planned = max(1, n_restarts)
    extra, start, least_peak = 0, 0, np.inf
    while start < planned:
        if start == 0 and refit_init == "custom":
            cold = [b.copy() for b in B_caller]
        elif start == 0:
            cold = _initialize_ntf(masked, n_components, None, refit_init,
                                   False, random_state)
            cold = [c if upd else b.copy()
                    for c, b, upd in zip(cold, B_stage1, update)]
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
        peak = _peak(cand)
        if _runaway(peak, x_max):
            # Never a candidate: it can fit the kept entries and be nonsense
            # off them, so neither its residual nor its peak ranks it.
            if np.isfinite(peak):
                least_peak = min(least_peak, peak)
        else:
            # One mask for every restart, so the residuals are comparable.
            obj = norm(X[keep] - _generate_tensor(cand)[keep])
            if obj < best_obj:
                best, best_obj = (cand, n_it, viol), obj
        start += 1
        if start == planned and best is None and extra < _DIVERGENCE_RETRIES:
            extra += 1
            planned += 1
    if info is not None:
        info.update(tau=tau_used, n_refits=start)
    if best is None:
        how = (f"the mildest reconstruction peaks at {least_peak:.3g}"
               if np.isfinite(least_peak) else "all were non-finite")
        error = DivergedFitError(
            f"Every one of {start} refits ran away from the data: {how}, "
            f"against a largest observed value of {x_max:.3g}. No solution is "
            "returned. The mask leaves some loadings undetermined; a lower "
            "rank or a different random_state may help, more iterations will "
            "not."
        )
        error.keep = keep          # the mask is sound even when no refit is
        raise error
    B, n_iter_refit, scaled_violation = best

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


def _fit_verified_polished(X, B, update, l1_reg, l2_reg, tol, max_iter,
                           random_state, verbose, info=None, holdout=_HOLDOUT,
                           cut=None, **settings):
    """The robust fit, checked on entries hidden before anything else.

    A share of the observed entries is hidden, the robust fit runs on the
    rest, and it is judged on the hidden entries the detector's own rule does
    not flag. An accepted fit is then refitted on everything, warm. With a
    ``cut``, a fit whose error exceeds it is tried once more on a new draw of
    hidden entries before it is refused; without, the error is only reported.
    Returns what ``_fit_polished_coordinate_descent`` does with
    ``return_mask``.
    """
    from sklearn.utils import check_random_state

    observed = ~np.isnan(X)
    rng = check_random_state(random_state)
    info = {} if info is None else info
    refuse = cut is not None
    splits = _SPLITS if refuse else 1
    failure = None
    for _ in range(splits):
        hidden = observed & (rng.random_sample(X.shape) < holdout)
        info["holdout_error"] = None
        try:
            fit, n_iter, keep, error, n_judged = _fit_and_judge(
                X, observed, hidden, [b.copy() for b in B], update, l1_reg,
                l2_reg, tol, max_iter, random_state, verbose, info, settings,
            )
        except DivergedFitError as diverged:
            failure = diverged
            continue
        info["holdout_error"] = error
        if verbose >= 1:
            print(f"hold-out: relative error {error:.3g} on {n_judged} "
                  "hidden entries")
        if not refuse or error <= cut:
            failure = None
            break
        failure = UnverifiedFitError(
            f"The fit explains the entries it was given but not the "
            f"{n_judged} hidden from it: relative error {error:.3g} on "
            f"those, above holdout_cut={cut:g}, on {splits} random draws of "
            "hidden entries. No solution is returned. A lower rank or a "
            "different random_state may help; on data a sound fit does not "
            "reproduce this closely, raise holdout_cut."
        )
        failure.keep = keep
    if failure is not None:
        raise failure

    # Accepted: everything but the flagged entries, warm from the accepted fit.
    B, n_iter_final, scaled_violation, _ = _fit_weighted_coordinate_descent(
        np.where(keep, X, np.nan), fit, update, l1_reg, l2_reg, _REFIT_TOL,
        max_iter, random_state, verbose, shuffle=settings.get("shuffle", False),
    )
    finite = np.isfinite(X)
    if _runaway(_peak(B), float(np.max(X[finite])) if finite.any() else 0.0):
        refusal = DivergedFitError(
            "The refit on all entries ran away from the data. No solution is "
            "returned."
        )
        refusal.keep = keep
        raise refusal
    _zero_dead_lines(B, keep)
    fitted = _generate_tensor(B)
    relative_error = norm(X[keep] - fitted[keep]) / max(norm(X[keep]), EPSILON)
    return (B, max(n_iter, n_iter_final), scaled_violation, relative_error, keep)


def _fit_and_judge(X, observed, hidden, B, update, l1_reg, l2_reg, tol,
                   max_iter, random_state, verbose, info, settings):
    """Robust fit without `hidden`, and its error on the hidden entries.

    Returns the factors, the iterations, the entries kept (the hidden ones
    that are not flagged included), the error and the number of entries it
    was measured on.
    """
    try:
        B, n_iter, _, _, keep, _, B_stage1 = _fit_polished_coordinate_descent(
            np.where(hidden, np.nan, X), B, update, l1_reg, l2_reg, tol,
            max_iter, random_state, verbose, return_weights=True, info=info,
            **settings,
        )
    except DivergedFitError as error:
        error.keep = error.keep | hidden      # hidden entries were not judged
        raise

    # The detector's rule on the hidden entries: its weight, or a fiber whose
    # training entries were all masked.
    residual = np.where(observed, X, 0.0) - _generate_tensor(B_stage1)
    live = observed & ~hidden & (np.nan_to_num(X) != 0)
    scale = max(float(np.mean(residual[live] ** 2)) if live.any() else 0.0, EPSILON)
    flagged = hidden & (np.exp(-residual ** 2 / scale) < info["tau"])
    seen = observed & ~hidden
    for dim in range(X.ndim):
        dead = ~np.moveaxis(keep, dim, -1).any(-1) & np.moveaxis(seen, dim, -1).any(-1)
        np.moveaxis(flagged, dim, -1)[dead] |= np.moveaxis(hidden, dim, -1)[dead]
    judged = hidden & ~flagged

    fitted = _generate_tensor(B)
    error = (norm(X[judged] - fitted[judged]) / max(norm(X[judged]), EPSILON)
             if judged.any() else np.inf)
    return B, n_iter, keep | judged, float(error), int(judged.sum())


def _concentration(keep, observed, threshold=_CONCENTRATED):
    """Concentrated fibers over every mode: the count, and its chance level.

    A fiber is concentrated when at least `threshold` of its observed entries
    are flagged. The second value is the count expected if the same number of
    flagged entries were scattered at random over the observed ones.
    """
    from scipy.stats import binom

    flagged = ~keep & observed
    n_obs = int(observed.sum())
    rate = flagged.sum() / n_obs if n_obs else 0.0
    count, expected = 0, 0.0
    for dim in range(keep.ndim):
        f = np.moveaxis(flagged, dim, -1).reshape(-1, keep.shape[dim]).sum(axis=1)
        seen = np.moveaxis(observed, dim, -1).reshape(-1, keep.shape[dim]).sum(axis=1)
        f, seen = f[seen >= _MIN_FIBER], seen[seen >= _MIN_FIBER]
        if not seen.size:
            continue
        need = np.ceil(threshold * seen - 1e-9)
        count += int((f >= need).sum())
        lengths, n_fibers = np.unique(np.stack([seen, need]), axis=1, return_counts=True)
        expected += float((n_fibers * binom.sf(lengths[1] - 1, lengths[0], rate)).sum())
    return count, expected


def _adaptive_mask(D, observed, n_components, tau):
    """Pick the threshold from the shape of the mask; return mask and threshold.

    Climbs `_TAU_LADDER` while the next rung has more concentrated fibers,
    and more than scattered flagging explains, or while nothing is flagged
    at all. The weights do not depend on the threshold, so the whole ladder
    is read off the one detector run.
    """
    from scipy.stats import poisson

    keep = _mask_from_weights(D, observed, n_components, tau)
    conc, _ = _concentration(keep, observed)
    budget = _MAX_MASKED * int(observed.sum())
    used = tau
    for factor in _TAU_LADDER[1:]:
        trial_tau = tau * factor
        if trial_tau > _TAU_CEILING:
            break
        empty = not (~keep & observed).any()
        trial = _mask_from_weights(D, observed, n_components, trial_tau)
        if int((~trial & observed).sum()) > budget:
            break
        trial_conc, chance = _concentration(trial, observed)
        beyond_chance = poisson.sf(trial_conc - 1, chance) < _CHANCE
        if empty or (trial_conc > conc and beyond_chance):
            keep, conc, used = trial, trial_conc, trial_tau
        else:
            break
    if _COMPLETE_LINES:
        conc, chance = _concentration(keep, observed)
        if conc and poisson.sf(conc - 1, chance) < _CHANCE:
            keep = _complete_lines(keep, observed)
    return keep, used


def _complete_lines(keep, observed, threshold=_CONCENTRATED):
    """Flag every observed entry of a fiber that is already concentrated."""
    flagged = ~keep & observed
    out = keep.copy()
    for dim in range(keep.ndim):
        f = np.moveaxis(flagged, dim, -1).sum(axis=-1)
        seen = np.moveaxis(observed, dim, -1).sum(axis=-1)
        full = (seen >= _MIN_FIBER) & (f >= np.ceil(threshold * seen - 1e-9))
        np.moveaxis(out, dim, -1)[full] = False
    return out


def _peak(B):
    """Largest value of the reconstruction; NaN when it is not finite."""
    fitted = _generate_tensor(B)
    return float(np.max(fitted)) if np.isfinite(fitted).all() else np.nan


def _runaway(peak, x_max):
    """True when a fit's scale has left the data's, or is not finite."""
    if not np.isfinite(peak):
        return True
    return x_max > 0 and peak > _DIVERGENCE_FACTOR * x_max


def _diverged(B, x_max):
    """True when a fit's scale has run away from the data's."""
    return _runaway(_peak(B), x_max)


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
