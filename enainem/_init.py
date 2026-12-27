"""Starting points for the factorization: truncated SVD and NNDSVD.

Depends only on ``_common``.
"""

from functools import reduce
from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import svds
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_non_negative
from sklearn.utils.extmath import randomized_svd

from ._common import EPSILON, norm

# The truncated SVD used by _nndsvd is iterative and starts from a random
# vector. NNDSVD exists to give a deterministic starting point, so that vector
# is an implementation detail: it takes a fixed seed of its own and ignores the
# estimator's random_state. Not exposed as a parameter; see DECISIONS.md.
_SVD_SEED = 0


def _svd(
    X: NDArray,
    k: int,
    use_randomized_svd: bool,
) -> Tuple[NDArray, NDArray, NDArray]:
    """Apply full or truncated SVD.

    X must be finite. Missing values are filled with the observed mean in
    `_initialize_ntf`, before `_nndsvd` and therefore before this is reached,
    so nothing here has to cope with them: neither scipy.sparse.linalg.svds
    nor numpy.linalg.svd accepts a NaN. That fill affects the starting point
    only -- the solver that follows excludes missing entries from the loss
    rather than imputing them.

    Which routine runs depends on the rank asked for. Below the smaller
    dimension, a truncated SVD: scipy.sparse.linalg.svds by default, or
    sklearn's randomized_svd with `use_randomized_svd`. Both are iterative and
    start from a random vector, so both are given `_SVD_SEED` rather than the
    estimator's `random_state`, which makes the initialization deterministic.
    At the smaller dimension or above, numpy.linalg.svd computes the full
    decomposition and no seed is involved at all.

    Parameters
    ----------
    X:          (nobs, ndim) data matrix. Must be finite.
    k:          number of singular values/vectors to find.
    use_randomized_svd:
                use sklearn's randomized_svd in place of
                scipy.sparse.linalg.svds for the truncated case.

    There is deliberately no random_state here. Both truncated routines are
    seeded with the module constant `_SVD_SEED`, so the initialization does
    not move with the estimator's seed.

    Returns
    -------
    U, s, V:    singular values and vectors (see numpy.linalg.svd and
                scipy.sparse.linalg.svds for details). The sign convention is
                fixed below so that Vt has a non-negative median, which
                matters because what follows splits the result into positive
                and negative parts.
    """
    if k < min(X.shape):
        # _SVD_SEED, not random_state: see the note where it is defined.
        if use_randomized_svd:
            U, s, Vt = randomized_svd(X, k, random_state=_SVD_SEED)  # type: ignore
        else:
            U, s, Vt = svds(X, k, random_state=_SVD_SEED)  # type: ignore

    else:
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        U = U[:, :k]
        s = s[:k]
        Vt = Vt[:k, :]

    # Ensure a majority of positive elements in Vt
    if np.median(Vt) < 0:
        U, Vt = -U, -Vt

    if k == 1:
        U, Vt = U[:, 0], Vt[0, :]

    return (U, s, Vt.T)


def _nndsvd(
    X: NDArray,
    n_components: int,
    use_randomized_svd: bool,
    dim_order: list[int],
    eps=1e-6,
) -> list[NDArray]:
    """Generalize NNDSVD to tensors, for NTF initialization.

    NNDSVD builds a non-negative starting point from a truncated SVD rather
    than from random values, which matters because the factorization that
    follows is non-convex. It is defined for matrices; this extends it to a
    tensor of any order in two steps.

    Step 1. Unfold the tensor along its largest mode and apply ordinary NNDSVD
    to the resulting matrix. That fixes the factor for that mode. The second
    factor of the SVD still carries every remaining mode, folded together.

    Step 2. Unravel those remaining modes one at a time, in decreasing order of
    size. For each component separately, reshape its column of the current
    second factor into a matrix over the next mode against the rest, and take a
    rank-1 SVD: the left vector becomes that mode's column for this component,
    the right vector carries the modes still to be unravelled. The last mode
    needs no SVD and is read off directly.

    The starting point is built from the data rather than drawn at random, and
    is fully deterministic: the iterative SVD underneath takes a fixed seed of
    its own (`_SVD_SEED`) rather than the estimator's `random_state`, so the
    initialization does not move when a caller changes seeds.

    Returns
    -------
        arrays (list[NDArray]): Basis vectors in each dimension of the tensor,
        returned in the caller's dimension order rather than in `dim_order`.

    References
    ----------
    C. Boutsidis, E. Gallopoulos: SVD based initialization: A head start for
    nonnegative matrix factorization. Pattern Recognition, 2008.

    Step 2 follows the sequential unfolding SVD, truncated to one term per
    component: J. Salmi, A. Richter, V. Koivunen, IEEE Trans. Signal Process.,
    2009; K. Batselier, H. Liu, N. Wong, SIAM J. Matrix Anal. Appl., 2015.
    """
    n_dims = X.ndim
    dim_restore = np.zeros(n_dims).astype(int)
    dim_restore[dim_order] = range(n_dims)
    Z_shape = [X.shape[dim] for dim in dim_order]
    Z = X.copy()
    Z = np.transpose(Z, axes=dim_order)
    B = [np.zeros((Z_shape[dim], n_components)) for dim in range(len(Z_shape))]
 
    # Step 1
    # Truncated SVD of Z
    U, S, V = _svd(Z.reshape(Z_shape[0], -1), n_components, use_randomized_svd)
    if n_components == 1:
        U = U[:, np.newaxis]
        V = V[:, np.newaxis]

    # nndsvd on U
    U_pos, V_pos = np.maximum(U, 0), np.maximum(V, 0)
    U_neg, V_neg = U_pos - U, V_pos - V

    for j in range(n_components):
        norm_u_pos, norm_v_pos = norm(U_pos[:, j]), norm(V_pos[:, j])
        norm_u_neg, norm_v_neg = norm(U_neg[:, j]), norm(V_neg[:, j])
        term1, term2 = norm_u_pos * norm_v_pos, norm_u_neg * norm_v_neg
        if term1 > term2:
            sigma = np.sqrt(term1 * S[j])
            U[:, j] = (U_pos[:, j] / norm_u_pos) * sigma
            V[:, j] = (V_pos[:, j] / norm_v_pos) * sigma
        else:
            sigma = np.sqrt(term2 * S[j])
            U[:, j] = (U_neg[:, j] / norm_u_neg) * sigma
            V[:, j] = (V_neg[:, j] / norm_v_neg) * sigma

        B[0] = np.ascontiguousarray(U)
        B[0][B[0] < eps] = 0

    # Step 2 on V
    for dim in range(1, len(Z_shape) - 1):
        shape_product = np.prod(Z_shape[dim + 1:])
        svd_results = [_svd(V[:, j].reshape(Z_shape[dim], shape_product), 1, use_randomized_svd) 
                       for j in range(n_components)]
        B_slices, S_values, V_slices = zip(*svd_results)
        Sigma = np.sqrt(np.column_stack(S_values))
        B[dim] = np.ascontiguousarray(
            np.maximum(np.column_stack(B_slices), 0) * Sigma
        )
        B[dim][B[dim] < eps] = 0
        V = np.column_stack(V_slices) * Sigma

    B[len(Z_shape) - 1] = np.ascontiguousarray(np.maximum(V, 0))
    return [B[dim] for dim in dim_restore]


def _initialize_ntf(
    X: NDArray,
    n_components: int,
    dim_order: Union[list[int], None],
    init: str,
    use_randomized_svd: bool,
    random_state: Union[int, None]=None,
) -> list[NDArray]:
    """Algorithms for NMF initialization.

    Computes an initial guess for the non-negative
    rank k matrix approximation for X: X = WH.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The data matrix to be decomposed.

    n_components : int
        The number of components desired in the approximation.

    init :  {'random', 'nndsvd', 'nndsvda', 'custom'}, default='nndsvd'
        Method used to initialize the procedure.
        Valid options:

        - 'random': non-negative random matrices, scaled with:
            sqrt(X.mean() / n_components).

        - 'nndsvd': Nonnegative Double Singular Value Decomposition (NNDSVD)
            initialization (better for sparse data)

        - 'nndsvda': NNDSVD with its zeros filled with the mean of X, to the
            power 2 / ndim (the mean itself for a matrix, as in
            scikit-learn). Better for dense data.

        - 'custom': use custom list of arrays B.
    
    dim_order : int or None, default=None
        The order of dimensions to be used in _nndsvd
        By default, dimensions are sorted by decreasing shape.

    random_state : int, RandomState instance or None, default=None
        Used when ``init`` == 'nndsvdar' or 'random'. Pass an int for
        reproducible results across multiple function calls.
        See :term:`Glossary <random_state>`.

    Returns
    -------
    B : List of NDarrays initializing the factorization.

    References
    ----------
    C. Boutsidis, E. Gallopoulos: SVD based initialization: A head start for
    nonnegative matrix factorization - Pattern Recognition, 2008
    http://tinyurl.com/nndsvd

    The generalization to tensors is described in _nndsvd.
    """
    if np.isnan(X).any():
        # The SVD-based initializations cannot see missing values, so they
        # start from the observed mean. Only the starting point is filled:
        # the solver itself optimizes over the observed entries alone.
        X = np.where(np.isnan(X), np.nanmean(X), X)

    
    n_dims = X.ndim
    check_non_negative(X, "NMF initialization")

    if dim_order is None:
        # order dimensions by decreasing shape
        dim_order = np.argsort(X.shape)[::-1]
    else:
        if len(dim_order) != n_dims or sorted(dim_order) != list(range(n_dims)):
            raise ValueError(
                f"dim_order: {dim_order} misdefined."
            )
    Z_shape = [X.shape[dim] for dim in dim_order]
    
    n_samples, n_features = Z_shape[0], reduce(lambda x, y: x*y, Z_shape[1:])

    if (
        init is not None
        and init != "random"
        and init != "custom"
        and n_components > min(n_samples, n_features)
    ):
        raise ValueError(
            "init = '{}' can only be used when "
            "n_components <= min(n_samples, n_features)".format(init)
        )

    if init is None:
        if n_components <= min(n_samples, n_features):
            init = "nndsvd"
        else:
            init = "random"

    if init == "random":
        rng = check_random_state(random_state)
        avg = (np.nanmean(X) / n_components) ** (1 / X.ndim)
        B = []
        for dim in range(n_dims):
            B.append(
            avg * rng.standard_normal(size=(X.shape[dim], n_components)).astype(
                X.dtype, copy=False
            )) 
        return [np.abs(B[dim], out=B[dim]) for dim in range(X.ndim)]
    else:
        if init == "custom":
            raise ValueError(
                "When init=='custom', B list must be provided. Set "
                "init='nndsvd' or 'random' to initialize B."
            )
        B = _nndsvd(X, n_components, use_randomized_svd, dim_order)
        if init == "nndsvda":
            fill = X.mean() ** (2 / X.ndim)
            for b in B:
                b[b == 0] = fill
        return B
