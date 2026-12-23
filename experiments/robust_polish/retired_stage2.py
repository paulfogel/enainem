"""The retired second stage, kept so the comparison stays reproducible.

Target Polish shipped a second stage that refitted against the true X under
weighted multiplicative rules with the final weights held fixed.  It was removed
on 24 Dec 2026: once the weights are binary, the Khatri-Rao separation survives
(METHODS.md section 1) and the masked fast-HALS estimates directly, reaching
0.0059 on column corruption where this reaches 0.2001.

Nobody ever used it -- not even its author, who did not trust it.  It is kept
here, not in the package, on the precedent of L1: removed at 2.0.0 but
reimplemented in its experiment script so the finding that removed it can still
be re-run.  The original also lives in the Advestis repository.

Call it with the factors a polished first stage produced.
"""

import numpy as np


def retired_weighted_refit(X, B, update, l1_reg, l2_reg, tol, max_iter,
                           random_state, verbose, strided, weights):
    """Weighted multiplicative refit against the true X, weights held fixed."""
    from functools import reduce
    import warnings

    from scipy.linalg import khatri_rao

    from enainem.core import (EPSILON, ConvergenceWarning, _ensure_minimum,
                              _generate_tensor, norm)

    n_dims = X.ndim
    D = weights
    # ------------------------------------------------------------------
    # Stage 2: refit against the true X, weights held fixed
    # ------------------------------------------------------------------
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


    return B, n_iter_refit, norm(X - _generate_tensor(B)) / max(norm(X), EPSILON)
