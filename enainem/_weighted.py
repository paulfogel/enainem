"""Weighted fast-HALS: factorization with missing values and no imputation.

Minimizes ``|| M * (X - [[B_0, ..., B_{n-1}]]) ||_F^2`` with M the 0/1
indicator of the observed entries, so missing values contribute nothing to the
loss. Nothing is filled in, and the factors are never asked to explain a value
that was not measured.

The one structural difference from the unweighted solver: for row i of mode d,

    b[i] = ( sum_j M[i,j] R[i,j] h[j] ) / ( sum_j M[i,j] h[j]^2 )

Unweighted, the denominator collapses to ``HtH[r,r]``, one scalar shared by
every row, which is what lets the ordinary solver work through the Gram
matrix. Under a mask it does not collapse: the curvature seen by row i depends
on which of its entries were observed. The alternating structure is unchanged
and ``b <- max(b, 0)`` remains exact. Derivation:
experiments/robust_polish/METHODS.md, section 1.

Two equivalent formulations
---------------------------
The numerator and denominator above can be reached two ways, whose costs
behave oppositely in the fraction of data missing. Both are implemented and
they agree to machine precision; `SPARSE_MAX_MISSING` dispatches between them.

`sparse`, used when little is missing. Write M = 1 - Z with Z the indicator of
the *missing* entries, and let X0 be X with missing entries set to 0. Splitting
the sums over j into "all j" minus "the missing j" gives

    num[i] = X0Ht[i,r] - (B HtH)[i,r] + sum_{j in Z_i} (B H.T)[i,j] h[j]
    den[i] = HtH[r,r]                 - sum_{j in Z_i} h[j]^2

The first two terms of num and the leading term of den are exactly what the
unweighted solver computes -- in particular den keeps the row-independent
HtH[r,r] -- so the Khatri-Rao Gram identity carries them, as it does in
`_hals.py`, and only the corrections are new. The sign of the num correction is positive
because X0 is zero at the missing entries, so subtracting their contribution
leaves the model term behind. Both corrections vanish when nothing is missing.
Cost is therefore proportional to how much is missing, not to the size of the
data -- O(nnz * k) against O(N * k).

Two details keep that promise. The den correction does not involve B at all,
so every component's is accumulated in one pass before the component loop. And
(B H.T) at the missing entries is carried in `bh` and corrected after each
component rather than recomputed: only column r moved, so bh += delta[rows] *
h[cols], which is O(nnz) rather than O(nnz * k).

`residual`, the exact form for when much is missing; since 2.5.0 the default
there is the fill-in solver below, and this form is reached only with
`FILLED_MIN_MISSING` raised. The masked residual R is carried
explicitly and corrected by a rank-1 update after each component,
R -= M * outer(delta, h). That costs O(N) per component whatever the mask
contains, so it overtakes the sparse form once the corrections above stop
being sparse. Measured near 15% missing on a 4894 x 111 problem at rank 10.

Filling in, when much is missing
--------------------------------
For a matrix, above `FILLED_MIN_MISSING`, the same loss is minimized another
way: the missing
entries are set to the current fit, a few ordinary sweeps are run on the
filled array, and the two steps alternate (`_fit_filled_coordinate_descent`).
A filled entry has zero residual, so it adds nothing to the loss and each
step lowers the loss over the observed entries. The values filled in are the
model's own and are discarded at the end; nothing is imputed from outside.

Relation to the published algorithm
-----------------------------------
This changes no result obtained on complete data: with no missing entries the
caller keeps the existing Cython path, which is left untouched.
"""

import warnings
from functools import reduce
from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray

from ._common import (
    EPSILON,
    _factor_change,
    _generate_tensor,
    _pin_scale,
    _scale_anchor,
)
from sklearn.utils.validation import check_random_state

# Above this fraction of missing entries the `sparse` correction stops being
# sparse and the `residual` form is cheaper. Measured near 0.15 on a
# 4894 x 111 problem at rank 10; the crossover is flat, so the exact value
# matters little.
SPARSE_MAX_MISSING = 0.15

# Above this fraction of missing entries a matrix is fitted by filling them in
# (`_fit_filled_coordinate_descent`): ordinary compiled sweeps on the matrix
# with its missing entries set to the current fit. Same loss, same solutions
# to about 3 decimals, and some 20 times faster than the `residual` form on a
# 1110 x 400 problem at rank 40 with 17% missing. Matrices only: on arrays of
# three modes or more it reaches the same solution but needed 265 to over
# 2,000 sweeps where the exact form is given 200, and gave wrong factors when
# cut short (DECISIONS.md). Set it to 1 to keep the exact forms at any
# fraction.
FILLED_MIN_MISSING = 0.15

# A denominator below this fraction of the unmasked one counts as zero.
_DEAD = 1e-10


def _unfold(T: NDArray, dim: int) -> NDArray:
    """Mode-`dim` unfolding, matching the convention of _fit_coordinate_descent."""
    order = [dim] + [i for i in range(T.ndim) if i != dim]
    return np.reshape(np.transpose(T, order), (T.shape[dim], -1))


def _others_khatri_rao(B: list, dim: int) -> NDArray:
    """Khatri-Rao product of every factor but `dim`, in unfolding order."""
    from functools import reduce

    from scipy.linalg import khatri_rao

    rest = [B[i] for i in range(len(B)) if i != dim]
    return rest[0] if len(rest) == 1 else reduce(khatri_rao, rest)


def _fit_weighted_coordinate_descent(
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
) -> Tuple[list[NDArray], int, float, float]:
    """Fast-HALS on the observed entries of `X`.

    Signature and return value match `_fit_coordinate_descent` exactly, so the
    two are interchangeable at the call site and the caller picks on whether
    any entry is NaN.

    Polishing is not available alongside this: it pulls the target toward its
    mean, which has no meaning for an entry that was never measured. The
    polished solver lives in `_polish.py` and refuses missing values for that
    reason.

    Parameters
    ----------
    X : ndarray
        Data, with missing entries marked by NaN. Those entries are excluded
        from the loss rather than imputed.

    The remaining parameters are those of `_fit_coordinate_descent` and carry
    the same meaning.

    Returns
    -------
    B, n_iter, scaled_violation, relative_error
        `relative_error` is computed over the observed entries only.
    """

    n_dims = X.ndim
    n_components = B[0].shape[1]
    B = [np.ascontiguousarray(b, dtype=np.float64) for b in B]
    rng = check_random_state(random_state)

    observed = ~np.isnan(X)
    M = observed.astype(np.float64)
    X0 = np.where(observed, X, 0.0)
    n_missing = X.size - int(observed.sum())
    if verbose >= 1:
        print(
            f"Applying weighted fast hals "
            f"({n_missing} missing of {X.size}, "
            f"{100 * n_missing / X.size:.1f}%)..."
        )

    # Normalize components prior to the updating loop, as on the dense path but
    # over observed entries only.
    avg = (np.nanmean(X) / n_components) ** (1 / n_dims)
    for dim in range(n_dims - 1):
        temp = np.maximum(np.mean(B[dim], axis=0), EPSILON) / avg
        B[dim] /= temp
        B[-1] *= temp
    B[-1] *= np.nanmean(X) / max(np.mean(_generate_tensor(B)), EPSILON)

    X_dims = [_unfold(X0, d) for d in range(n_dims)]
    M_dims = [_unfold(M, d) for d in range(n_dims)]
    miss = [np.nonzero(m == 0) for m in M_dims]
    use_sparse = n_missing <= SPARSE_MAX_MISSING * X.size

    # A slice with no observed entry leaves its row of that mode's factor
    # undetermined: every component's denominator is zero, so the row keeps
    # whatever the initialization gave it. The rest of the fit is unaffected,
    # so this is a warning rather than an error. ISM refuses the analogous
    # case outright, where it collapses a whole view.
    for dim in range(n_dims):
        blank = ~observed.any(axis=tuple(d for d in range(n_dims) if d != dim))
        if blank.any():
            warnings.warn(
                f"{int(blank.sum())} of {blank.size} entries along mode {dim} "
                "have no observed value; their factor rows are undetermined and "
                "keep their initial values.",
                UserWarning,
            )

    if n_dims == 2 and n_missing > FILLED_MIN_MISSING * X.size:
        return _fit_filled_coordinate_descent(
            X, B, update, l1_reg, l2_reg, tol, max_iter, random_state, verbose,
            shuffle=shuffle)

    norm_X = max(np.linalg.norm(X0), EPSILON)
    violation_init = None
    scaled_violation = 0.0

    # Scale pinned on unpenalized modes when only some are penalized, as in
    # _fit_coordinate_descent.
    anchor, free = _scale_anchor(l1_reg, l2_reg, update)

    for n_iter in range(1, max_iter + 1):
        violation = 0.0
        if anchor is not None:
            B_prev = [b.copy() for b in B]
        for dim in range(n_dims):
            if not update[dim]:
                continue
            H = _others_khatri_rao(B, dim)
            Xd, Md = X_dims[dim], M_dims[dim]
            n = Xd.shape[0]
            order = rng.permutation(n_components) if shuffle else range(n_components)

            if use_sparse:
                rows, cols = miss[dim]
                X0Ht = Xd @ H
                # Khatri-Rao Gram identity; no gain for a matrix, large from
                # three modes up. The MTTKRP above still needs H.
                HtH = reduce(
                    np.multiply,
                    [B[i].T @ B[i] for i in range(n_dims) if i != dim],
                )
                any_missing = rows.size > 0
                if any_missing:
                    # Gathered once per sweep rather than once per component.
                    Hc = H[cols]
                    # The denominator correction does not involve B, so every
                    # component's is accumulated in a single pass.
                    den_corr = np.stack(
                        [
                            np.bincount(rows, weights=Hc[:, j] ** 2, minlength=n)
                            for j in range(n_components)
                        ],
                        axis=1,
                    )
                    # (B H^T) at the missing entries, kept current below.
                    bh = np.einsum("ik,ik->i", B[dim][rows], Hc)
                for r in order:
                    num = X0Ht[:, r] - B[dim] @ HtH[:, r]
                    den = HtH[r, r] + l2_reg[dim]
                    if any_missing:
                        hc = Hc[:, r]
                        num = num + np.bincount(rows, weights=bh * hc, minlength=n)
                        den = den - den_corr[:, r]
                    b_old = B[dim][:, r].copy()
                    grad = -num + l1_reg[dim] + l2_reg[dim] * b_old
                    pg = np.where(b_old > 0, grad, np.minimum(grad, 0.0))
                    violation += np.abs(pg).sum()
                    b_new = np.maximum(
                        b_old - grad / np.maximum(den, EPSILON), 0.0
                    )
                    if any_missing:
                        # No observed entry carries this loading: den is the
                        # rounding of a difference, so leave the loading alone.
                        b_new = np.where(den > _DEAD * HtH[r, r], b_new, b_old)
                    B[dim][:, r] = b_new
                    if any_missing:
                        # Only column r moved, so the stored inner product is
                        # corrected rather than recomputed.
                        bh += (b_new - b_old)[rows] * hc
            else:
                # Masked residual for this unfolding, kept current in the loop.
                R = Md * (Xd - B[dim] @ H.T)
                buf = np.empty_like(R)
                h2 = H * H
                for r in order:
                    h = H[:, r]
                    num = R @ h
                    den = Md @ h2[:, r] + l2_reg[dim]
                    b_old = B[dim][:, r].copy()
                    grad = -num + l1_reg[dim] + l2_reg[dim] * b_old
                    pg = np.where(b_old > 0, grad, np.minimum(grad, 0.0))
                    violation += np.abs(pg).sum()
                    b_new = np.maximum(
                        b_old - grad / np.maximum(den, EPSILON), 0.0
                    )
                    delta = b_new - b_old
                    if np.any(delta):
                        np.outer(delta, h, out=buf)
                        buf *= Md
                        R -= buf
                        B[dim][:, r] = b_new

            if dim in free:
                _pin_scale(B, dim, anchor, avg)

        if anchor is not None:
            violation = _factor_change(B, B_prev)
        if n_iter == 1:
            violation_init = violation
            if violation_init == 0:
                break
        scaled_violation = violation / max(violation_init, EPSILON)
        if verbose >= 2:
            print(f"iteration {n_iter}, violation {scaled_violation:.6f}")
        if scaled_violation <= tol:
            if verbose >= 1:
                print(f"Converged at iteration {n_iter}")
            break

    relative_error = np.linalg.norm(M * (X0 - _generate_tensor(B))) / norm_X
    return (B, n_iter, scaled_violation, relative_error)


def _fit_filled_coordinate_descent(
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
    sweeps: int = 5,
) -> Tuple[list[NDArray], int, float, float]:
    """Fast-HALS on the observed entries of `X`, by filling the others in.

    The missing entries are set to the current fit, a few ordinary fast-HALS
    sweeps are run on the filled array, and the two steps alternate. Each
    step lowers the loss over the observed entries, the same loss as
    `_fit_weighted_coordinate_descent`, at the cost of an ordinary sweep
    whatever the number of missing entries. It stops when that loss falls by
    less than `tol`, relatively, between two fills.

    Signature and return value match `_fit_weighted_coordinate_descent`;
    `scaled_violation` is the last relative fall of the loss.
    """
    from ._hals import _fit_coordinate_descent

    observed = ~np.isnan(X)
    filled = np.where(observed, X, np.nanmean(X))
    scale = max(np.linalg.norm(X[observed]), EPSILON)
    previous, change, n_iter = None, np.inf, 0
    while n_iter < max_iter:
        step = min(sweeps, max_iter - n_iter)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            B = _fit_coordinate_descent(
                filled, B, update, l1_reg, l2_reg, 0.0, step, random_state,
                0, shuffle=shuffle)[0]
        n_iter += step
        fitted = _generate_tensor(B)
        loss = np.linalg.norm(X[observed] - fitted[observed]) / scale
        np.copyto(filled, fitted, where=~observed)
        if previous is not None:
            change = (previous - loss) / max(previous, EPSILON)
            if verbose == 2:
                print(f"#{n_iter} relative fall of the loss: {change}")
            if 0 <= change <= tol:
                break
        previous = loss
    return (B, n_iter, change, loss)
