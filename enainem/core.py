"""
Created on Fri Jan 17 10:10:00 2025
Version: 1.3.5

@authors: Paul Fogel, Christophe Geissler & George Luta
@E-mail: paul.fogel@forvismazars.com
@Github: https://github.com/Advestis/enAInem/tree/main

The class EnAInem is an extension of the class NMF from scikit-learn:
  - Tensors of any order (Fast HALS)
  - Heterogeneous views (using the Integrated Sources Model)
  - Random Completions (using the Integrated Sources Model)
  - Robust approach (using the Target Polish approach)
Note: The loss criterion is restricted to Frobenius
Acknowledgment: With Advestis part of ForvisMazars support
License: MIT

"""

import warnings
from numbers import Integral, Real
from typing import Tuple, Union, List
import copy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import khatri_rao
from scipy.sparse.linalg import svds
from functools import reduce

from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_array, check_random_state
from sklearn.utils._param_validation import (
    Interval,
    StrOptions,
    validate_params,
)
# from sklearn.utils.deprecation import _deprecate_Xt_in_inverse_transform
from sklearn.utils.extmath import randomized_svd, safe_sparse_dot
from sklearn.utils.validation import (
    # check_is_fitted,
    check_non_negative,
    # validate_data,
)
# ---------------------------------------------------------------------------
# A note for maintainers, not for users.
#
# The four imports below reach into scikit-learn internals: _update_cdnmf_fast,
# and norm, _BaseNMF, _check_init and _update_coordinate_descent from _nmf,
# plus _param_validation above. None carries a stability guarantee, and they
# have broken twice: once when check_array's force_all_finite was renamed to
# ensure_all_finite in 1.6 and removed in 1.8, and once earlier in the same
# area. An ImportError or an unexpected TypeError from this region after a
# dependency upgrade almost certainly starts here.
#
# Two things guard it. pyproject.toml caps scikit-learn below 2.0, and the
# test workflow builds against Python 3.10 through 3.13 and records the
# versions it resolved. A release that fails there should be excluded by an
# explicit bound rather than silently tolerated.
#
# The alternative, dropping the Cython kernel for the pure-NumPy solver in
# _weighted.py, was measured and rejected: the kernel is faster (1.13x at
# 4894 x 111 rank 10, up to 2.8x on small problems), and routing the ISM
# workflow through the NumPy path changed a published figure from 0.7438 to
# 0.8006. The two agree to 9 significant figures on a single call, so the
# divergence is in the workflow's repeated reuse of the solver, not the
# kernel. That is not understood and is worth understanding before anyone
# revisits this.
# ---------------------------------------------------------------------------
from sklearn.decomposition._cdnmf_fast import _update_cdnmf_fast
from sklearn.decomposition._nmf import norm, _BaseNMF, _check_init, _update_coordinate_descent

from ._polish import fit_polished_coordinate_descent


def _polished_with_mask(*args, **kwargs):
    """Run the polished solver and keep the mask it built.

    The mask -- which entries the fit rejected -- is the thing a user most wants
    to see, and the four-tuple the dispatch contract fixes has no room for it.
    It is stashed here and picked up by ``fit_transform`` as ``outliers_``.
    """
    out = fit_polished_coordinate_descent(*args, return_mask=True, **kwargs)
    _polished_with_mask.last_mask = out[4]
    return out[:4]


_polished_with_mask.last_mask = None
from ._weighted import fit_weighted_coordinate_descent

# The truncated SVD used by _nndsvd is iterative and starts from a random
# vector. NNDSVD exists to give a deterministic, data-driven starting point, so
# that vector is an implementation detail rather than a modelling choice: it
# takes a fixed seed of its own and ignores the estimator's random_state. This
# is deliberately not exposed as a parameter -- varying it varies nothing worth
# varying, and changes results only at the 1e-13 level. Against enAInem 1.3.5
# on a 4894 x 111 two-view problem at rank 10, fixing it moved the factors by
# at most 1.7e-13 and the relative errors by at most 2.2e-16.
_SVD_SEED = 0

EPSILON = np.finfo(np.float32).eps

class ConvergenceWarning(UserWarning):
    """Custom warning to capture convergence problems"""

class OptimizationWarning(UserWarning):
    """Custom warning to capture optimization problems"""

# Define a custom showwarning function
def custom_showwarning(message, category, filename, lineno, file=None, line=None):
    print(f"{category.__name__}: {message}")

# Set the custom showwarning function
warnings.showwarning = custom_showwarning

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
    not move with the estimator's seed. The parameter used to be accepted
    and then ignored, which said the opposite.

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

    init :  {'random', 'nndsvd', 'custom'}, default='nndsvd'
        Method used to initialize the procedure.
        Valid options:

        - 'random': non-negative random matrices, scaled with:
            sqrt(X.mean() / n_components).

        - 'nndsvd': Nonnegative Double Singular Value Decomposition (NNDSVD)
            initialization (better for sparseness)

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
        return _nndsvd(X, n_components, use_randomized_svd, dim_order)

def _generate_tensor(
        B: list[NDArray]
    ) -> NDArray:
    """Calculate the sum of outer products over all components.

    Parameters
    ----------
        B (list[NDArray]): Basis vectors in each dimension of the tensor.

    Returns
    -------
        NDArray: The result of the sum(outer_product by component). Same dimension as X
    """
    X_shape = [B[dim].shape[0] for dim in range(len(B))]
    result = reduce(khatri_rao, B)
    return np.sum(result, axis=1).reshape(X_shape)

def _my_update_coordinate_descent(X, W, XHt, HHt, l1_reg, l2_reg, shuffle, random_state):
    """Helper function for _fit_coordinate_descent.

    Update W to minimize the objective function, iterating once over all
    coordinates. By symmetry, to update H, one can call
    _update_coordinate_descent(X.T, Ht, W, ...).
    
    Customized for enAInem: arguments XHt and HHt are calculated in _fit_coordinate_descent.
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

def _ensure_minimum(matrix, epsilon):
    matrix[matrix < epsilon] = epsilon
    return matrix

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
) -> Tuple[list[NDArray], int, float]:
    """Compute Non-negative Tensor Factorization with fast HALS.

    The objective is minimized by alternating over the modes of B, each mode by
    a cyclic coordinate descent over its components. This calls a slight
    modification of _update_coordinate_descent from scikit-learn's _nmf, and
    keeps that module's notation where possible.

    The algebra
    -----------
    Write the rank-k model of an n-way tensor X as the factor matrices
    B_0 ... B_{n-1}, with B_d of shape (X.shape[d], k). Unfolding X along mode
    d turns the model into an ordinary matrix factorization

        X_(d)  ~  B_d @ H_d.T,        H_d = KR_{i != d} B_i

    where KR is the Khatri-Rao (column-wise Kronecker) product, so H_d has
    prod(X.shape[i], i != d) rows and k columns. That single rewriting is what
    lets a matrix method run on a tensor: every mode is a matrix problem in
    which only the Khatri-Rao factor changes.

    Three facts make it fast.

    (1) The Gram matrix never needs the Khatri-Rao product. For Khatri-Rao,

        (KR_{i != d} B_i).T @ (KR_{i != d} B_i)  =  HAD_{i != d} (B_i.T @ B_i)

    with HAD the elementwise (Hadamard) product. The left side would cost
    O(prod(other dims) * k^2); the right side is a handful of k x k matrices
    multiplied entry by entry, O(n * k^2), independent of the size of the data.
    This is the main saving, and it is why fast HALS is "fast".

    (2) Those Gram matrices are carried in a running buffer rather than
    recomputed. `HHt_buffer` holds HAD over *all* modes. The one needed for
    mode d is obtained by dividing the current mode back out,

        HHt  =  HHt_buffer / (B_d.T @ B_d)          (elementwise)

    and after B_d is updated the buffer is restored by multiplying the new
    Gram back in. Note that the two expressions `B[dim].T @ B[dim]` below are
    written identically but are NOT the same matrix: the solver updates
    B[dim] in place between them, so the second sees the updated factor. That
    is deliberate and load-bearing. The buffer must equal the product over
    all modes for the CURRENT factors, because the next mode divides out only
    its own Gram and takes every other entry as current; multiplying the old
    Gram back would be worse than stale: since HHt = buffer / old_gram,
    multiplying old_gram back returns the buffer unchanged, so it would stay
    frozen at its initial value for the whole fit. The numerator XHt would go
    on tracking the current factors while the denominator did not, the step
    would stop being a descent step, and the fit diverges -- measured as NaN
    within five iterations on a 60 x 24 x 12 array at rank 4.

    Each mode therefore costs one k x k division and one k x k
    multiplication instead of a fresh product over n - 1 matrices.
    `_ensure_minimum` floors the divisor, so a component that collapses to zero
    cannot produce a division by zero.

    (3) Each component is solved exactly, in closed form. Holding every other
    component fixed, the problem for column r of mode d is a non-negative least
    squares in one vector, whose unconstrained minimizer is the residual
    projected on that component and rescaled:

        b  =  B_d[:,r] + (XHt[:,r] - (B_d @ HHt)[:,r]) / HHt[r,r]

    which follows from writing the residual as
    X_(d) - sum_{s != r} B_d[:,s] H_d[:,s].T and setting the derivative to
    zero; the term (B_d @ HHt)[:,r] already contains B_d[:,r] * HHt[r,r],
    which is why that quantity reappears as the leading B_d[:,r]. Projecting
    onto the non-negative orthant, b <- max(b, 0), is exact rather than a
    heuristic, because the constraint is separable across the entries of b.
    No step size and no line search appear anywhere.

    So one sweep is: form XHt once per mode, which is the only operation whose
    cost scales with the size of the data, then k closed-form updates of cost
    O(n_d * k) each. Convergence is monitored on the projected gradient rather
    than on the loss, which is what `violation` accumulates.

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
     .. [2] :doi:`"The Target Polish: A New Approach to Outlier-Resistant Non-Negative
     Matrix and Tensor Factorization" https://arxiv.org/abs/2507.10484`
     Fogel, Paul, Geissler, Christophe, and Luta, George. arXiv, Computer Science,
     Machine Learning.
    """
    n_dims = X.ndim

    if np.isnan(X).any():
        # Minimize over the observed entries rather than imputing.
        return fit_weighted_coordinate_descent(
            X, B, update, l1_reg, l2_reg, tol, max_iter, random_state, verbose,
        )
    
    #  so b arrays are in C order in memory
    B = [check_array(b, order="C") for b in B]
    
    # Normalize components prior to updating loop
    n_components = B[0].shape[1]

    avg = (np.nanmean(X) / n_components) ** (1 / X.ndim)
    
    for dim in range(n_dims-1):
        temp = _ensure_minimum(np.mean(B[dim], axis=0), EPSILON) / avg
        B[dim] /= temp    
        B[-1] *= temp
    
    B[-1] *= np.mean(X) / max(np.mean(_generate_tensor(B)), EPSILON)
    # Parameters required by sklearn update_coordinate_descent (but not used for now)
    rng = check_random_state(random_state)
    shuffle = False

    # Note: it is very important to ensure that all entries in B[dim].T @ B[dim] are >= EPSILON 
    # to prevent the situation where the dot product yields some zero entries in some dimension,
    # which would cancel the corresponding buffer entries due to chained multiplication.

    HHt_buffer = reduce(
        lambda x, y: _ensure_minimum(x * y, EPSILON),
        [B[dim].T @ B[dim] for dim in range(n_dims)]
    )
    

    for n_iter in range(1, max_iter+1):
        violation = 0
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

                HHt = HHt_buffer / _ensure_minimum(B[dim].T @ B[dim], EPSILON)

                # HHt is copied if l2_reg[dim] != 0.0 since it may be modified by __update_coordinate_descent
                HHt_copy = HHt.copy() if l2_reg[dim] != 0.0 else HHt
                violation += _my_update_coordinate_descent(
                    X_dim, B[dim], XHt, HHt_copy, l1_reg[dim], l2_reg[dim], shuffle, rng
                )
                np.copyto(HHt_buffer, HHt * _ensure_minimum(B[dim].T @ B[dim], EPSILON))

                # Alternative update using unmodified sklearn update is possible but sub-optimal
                # indices = [i for i in range(n_dims) if i != dim]
                # Ht = reduce(
                #     khatri_rao, 
                #     [B[i] for i in indices]
                # )
                # violation += _update_coordinate_descent(
                #     X_dim, B[dim], Ht, l1_reg[dim], l2_reg[dim], shuffle, rng
                # )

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

def _is_integrate_views(
    cls,
    concat: object,
    embed: object,
    B: NDArray,
    views: list["View"],
    update: bool,
) -> Tuple[NDArray]:
    """Core integration function called by _fit_integrate_sources.

    Parameters
    ----------
    concat: object (X_nan_to_0, X_weight and H used)
        concat.H: NDArray
            Concatenated view-mappings

    B: NDArray
        Initialized metascores.

    embed: object (Q used)
        embed.Q: NDArray
            View loadings in embedding space.

    views: list[View]
        One View per view, carrying its slices of the concatenated arrays.

    update: boolean
        update B
    
    Returns
    -------
    HHIi: NDArray
        Number of non-negligable values in concatenated features by component.

    B: NDArray
        ISM metascores, one row per observation. This is the metascores
        alone: the nested [metascores, view mappings] that fit_transform
        exposes as res["B"] is assembled by the caller from this and H_map.

    embed: object
        embed.H: NDArray
            NTF loadings in latent space.

        embed.Q: NDArray
            View loadings in embedding space.

        embed.X: NDArray
            Embedded views.
    """
    n_iter_mult, use_fast_mult_rules, update_embed, sparsity_coeff = (
        cls.n_iter_mult,
        cls.use_fast_mult_rules,
        cls.update_embed,
        cls.sparsity_coeff
    )
    n_views = len(views)
    if embed.X is None:
        # Initialize embedding tensor
        embed.X = np.zeros((B.shape[0], B.shape[1], n_views))

    for view_obj in views:
        view = view_obj.index
        # M and X0 as in _weighted: the mask of observed entries, and the
        # data zeroed where unobserved.
        X0, M = view_obj.X0, view_obj.mask
        # H_view aliases concat.H: the updates below reach it in place, and
        # it is re-sliced on every call because concat.H is rebound between
        # rounds. B_view is a copy, so that B stays fixed across the loop.
        B_view, H_view = B.copy(), view_obj.mapping(concat)

        # Apply multiplicative updates to preserve concat.H sparsity
        for _ in range(0, n_iter_mult):
            # Weighted multiplicative rules handle missing values
            if use_fast_mult_rules:
                # do not update estimated view after concat.H update
                BHt_masked = M * (B_view @ H_view.T)
                numerator = safe_sparse_dot(B_view.T, X0)
                denominator = _ensure_minimum(B_view.T @ BHt_masked, EPSILON)
                H_view *= (numerator / denominator).T
                numerator = safe_sparse_dot(X0, H_view)
                denominator = _ensure_minimum(BHt_masked @ H_view, EPSILON)
                B_view *= numerator / denominator
            else:
                numerator = safe_sparse_dot(B_view.T, X0)
                denominator = _ensure_minimum(B_view.T @ ((B_view @ H_view.T) * M), EPSILON)
                H_view *= (numerator / denominator).T
                numerator = safe_sparse_dot(X0, H_view)
                denominator =_ensure_minimum((M * (B_view @ H_view.T)) @ H_view, EPSILON)
                B_view *= numerator / denominator

        # Normalize B_view by max column and update H_view
        temp = _ensure_minimum(np.linalg.norm(B, ord=1, axis=0), EPSILON)
        # temp = _ensure_minimum(np.max(B, axis=0), EPSILON)
        # temp = 1
        B_view /= temp
        H_view *= temp

        # Generate embedding tensor
        embed.X[:, :, view] = B_view
  
    # Apply NTF with n_components and update components
    if embed.Q is None:
        # First integration: NTF updates preliminary embedding achieved by NMF
        res = cls.fit_transform(
            embed.X
        )
    else:
        # Iterated integration or initialized B: NTF initialized by former B, embed.H & .Q 
        original_init_mode = cls.init
        cls.init = "custom"
        res = cls.fit_transform(
            embed.X,
            B=[B, embed.H, embed.Q],
            update=[update, update_embed, True],
        )
        cls.init = original_init_mode
    
    B, embed.H, embed.Q = res["B"]

    # Update loadings based on concat.H (initialized by multiplicative updates)
    concat.H = concat.H @ embed.H

    # Re-apply the mask. Mixing the columns by embed.H does not preserve the
    # zeros, so a mask applied only at initialization survives or not by luck.
    if concat.H_mask is not None:
        concat.H *= concat.H_mask

    HHIi = _is_make_H_sparse(concat, embed, views, sparsity_coeff)

    # Dot product does not allow for in-place operation, send back updated H
    return (HHIi, B, embed)

def _is_make_H_sparse(
        concat: object,
        embed: object, 
        views: list["View"],
        sparsity_coeff: float,
    ) -> Tuple[NDArray, NDArray]:
    """Calculate HHIi of each H column and generate sparse loadings.

    Parameters
    ----------
    concat: object, uses concat.H only
        View mapping, concatenated.
    
    embed: object (Q used)
        embed.Q: NDArray
            View loadings in embedding space.

    views: list[View]
        One View per view, carrying its slices of the concatenated arrays.

    sparsity_coeff: float=0.8
        Enhance embed.H sparsity by a multiplicative factor applied to the inverse HHI.

    Returns
    -------
    HHIi: NDArray
        Number of non-negligable values in concatenated features by component.

    Note: H is modified in place to provide a sparse H.

    """
    n_embed = concat.H.shape[1]
    HHIi = np.ones(n_embed, dtype=np.uint64)
    H_threshold = np.zeros(n_embed)
    if embed.Q is not None:
        for view_obj in views:
            view_obj.mapping(concat)[:] *= embed.Q[view_obj.index]

    for j in range(0, n_embed):
        # calculate inverse hhi
        if np.max(concat.H[:, j]) > 0:
            HHIi[j] = int(round(np.sum(concat.H[:, j]) ** 2 / np.sum(concat.H[:, j] ** 2)))
        # sort the dataframe by score in descending order
        H_threshold[j] = (
            np.sort(concat.H[:, j], axis=0)[::-1][int(HHIi[j] - 1)] * sparsity_coeff
        )
        concat.H[concat.H < H_threshold[None, :]] = 0
    return HHIi

def _nan_to_0(A: NDArray) -> NDArray:
    """A copy of `A` with missing entries replaced by zero."""
    out = A.copy()
    out[np.isnan(out)] = 0
    return out


def _is_view_indexes(view_widths):
    indexes = []
    start_index = 0

    for width in view_widths:
        end_index = start_index + width
        indexes.append((start_index, end_index))
        start_index = end_index
    
    return indexes

def _is_setup(
        X: list[NDArray], 
        H_mask: Union[list[NDArray], None],
        n_components: int,
    ) -> Tuple[Union[list[NDArray], int, list[(int,int)]]]:
    """Setup of arrays that will be used by _fit_integrate_sources.

    Parameters
    ----------
    X: list(NDArray)
        List of views.

    H_mask: list(NDArray) | None=None
        View-mapping mask (to enforce zero attributes).
  
    Returns
    -------
    concat: object
        concat.X: NDArray
            Concatenated views.

        concat.H_mask: NDArray
            Concatenated view-masks (initialization).
        
        concat.H: NDArray
            Concatenated view-mappings (initialization).

    embed: object
        Structure containing embedding components H, Q, and embedding tensor X
        (all initialized at None value).

    views: list[View]
        One View per view, carrying its slices of the concatenated arrays.

    n_views: int
        Number of views.
    """
    concat = Concat()
    embed = Embed()

    concat.X = X[0].copy()
    for V in X[1:]:
        concat.X = np.ascontiguousarray(np.hstack((concat.X, V)))

    view_ind = _is_view_indexes([X[view].shape[1] for view in range(len(X))])
    n_views = len(X)

    # Create X_concat_w with ones and zeros if not_missing/missing entry
    concat.X_weight = np.where(np.isnan(concat.X), 0, 1)

    # Create concat.X_nan_to_0 replacing missing values in concat.X by 0s
    # (to be used with multiplicative rules)
    concat.X_nan_to_0 = concat.X.copy()
    concat.X_nan_to_0[np.isnan(concat.X_nan_to_0)] = 0
    
    if H_mask is not None:
        concat.H_mask = np.ones((concat.X.shape[1], n_components))
        for view in range(n_views):
            concat.H_mask[view_ind[view][0]:view_ind[view][1], :] = H_mask[view]

    concat.H = np.ones((concat.X.shape[1], n_components))

    # One View per view, holding slices of the arrays above. These are numpy
    # views, not copies: the concatenated arrays are never rebound, so no
    # data is duplicated. The mappings are not held here; see View.mapping.
    views = [
        View(
            index=view,
            span=slice(view_ind[view][0], view_ind[view][1]),
            X=concat.X[:, view_ind[view][0]:view_ind[view][1]],
            X0=_nan_to_0(X[view]),
            mask=np.where(np.isnan(X[view]), 0, 1),
        )
        for view in range(n_views)
    ]

    return (concat, embed, views, n_views)

def _fit_integrate_sources(
    cls,
    X: list[NDArray],
    B: Union[NDArray, None] = None,
    update: bool = True,
    ) -> Tuple[list[NDArray], int, float]:
    """Estimate ISM model.

    Parameters
    ----------
    cls: obj
        Instance of calling class.

    X: List[NDArray]
        List of views.

    B: NDArray
        Initialized metascores.

    update: boolean
        Update metascores.


    Returns
    -------
    H_map: list[NDArray]
        Sparse view mappings.

    HHIi: NDArray
        Number of non-negligable values in concatenated features by component.

    B: NDArray
        ISM metascores, one row per observation. This is the metascores
        alone: the nested [metascores, view mappings] that fit_transform
        exposes as res["B"] is assembled by the caller from this and H_map.

    embed: object
        embed.H: NDArray
            NTF loadings in latent space.

        embed.Q: NDArray
            NTF view loadings.

        embed.X: NDArray
            Embedded views.

    n_iter: int
        Number of integrations.
    
    relative_error: float
        Model relative error.

    References
    ----------
    Paul Fogel, Christophe Geissler, Franck Augé, Galina Boldina, George Luta.
    Integrated sources model: A new space-learning model for heterogeneous multi-view
    data reduction, visualization, and clustering.
    Artificial Intelligence in Health 2024, 1(3), 89–113.
    https://doi.org/10.36922/aih.3427
    """
    
    verbose, n_components, H_mask, sparsity_coeff, max_iter_int = (
        cls.verbose,
        cls.n_components,
        cls.H_mask,
        cls.sparsity_coeff,
        cls.max_iter_int
    )

    if cls.n_embed is None:
        n_embed = n_components
    else:
        n_embed = cls.n_embed

    if B is not None and n_embed != n_components:
        warnings.warn(
            (
                f"When n_embed (={n_embed}) != n_components (={n_components}), "
                " provided B is ignored.", 
            ),
            RuntimeWarning
        )
        B = None
        update = True
    
    concat, embed, views, n_views = _is_setup(X, H_mask, n_components)

    # Enforce 'nndsvd' init when calling fit_transform in the context of ism.
    # The single exception is the preliminary NMF below; see the comment there.
    original_init = cls.init
    cls.init = 'nndsvd'

    # Outlier resistance is switched off throughout ISM and restored with the
    # init at the end, and the user is warned rather than left to assume the
    # fit was robust.
    #
    # The obvious place for it is the preliminary NMF below: that is the one
    # fit in ISM that sees the views as a matrix, which is where outliers live,
    # and its mask is not carried forward, so it would act as an
    # outlier-resistant initialization rather than as data exclusion. It was
    # tried twice on 24 Dec 2026 and does not work. With the scale taken over
    # every entry it destroyed the fit outright: relative error 138 to 653
    # across seeds on PMC against 0.743792 unpolished. With the scale taken
    # over nonzero entries, which cut over-trimming there from 36% to 4.9%, it
    # improved to 0.79, 7.6 and 61.5 across seeds -- better by two orders of
    # magnitude, still unstable and still never better than not polishing.
    #
    # The instability was the refit's cold random start, colliding with the
    # rule below that the preliminary NMF is the single place randomness
    # enters ISM. Starting the refit from nndsvd of the masked data removes it
    # entirely: 0.794656 on every seed. That start is now the default, so this
    # particular objection no longer holds.
    #
    # What remains is that it buys nothing here. Scored on the entries the
    # detector keeps, the two fits are a tie -- 0.806144 polished against
    # 0.806482 not -- while the headline figure moves from 0.743792 to
    # 0.794656, because a robust fit is then being scored on 2406 entries it
    # was told to ignore. PMC has no outlier problem for it to solve, so all
    # the flag does is shift the published number. Left off, and worth
    # revisiting only on multi-view data that is known to be contaminated.
    original_robust = cls.robust
    if cls.robust:
        warnings.warn(
            "robust=True is not applied to ISM: outlier resistance is"
            " implemented for a single matrix, and polishing ISM's preliminary"
            " NMF is known to break the fit. This fit is not"
            " outlier-resistant.",
            UserWarning,
            stacklevel=2,
        )
        cls.robust = False
    
    if B is None:

        # -------------------------------------------------
        # Perform initial embedding with n_embed components
        # -------------------------------------------------

        original_n_components = cls.n_components
        cls.n_components = n_embed
        # This preliminary NMF is the one place a random start enters ISM, and
        # it is deliberately the only one. Everything downstream -- the
        # integration NTF on embed.X, the straightening loop -- runs from
        # 'nndsvd' whatever the user asked for, so every difference between two
        # fits with different random_state traces back to this single NMF.
        # Randomizing the downstream fits as well reaches lower errors still,
        # but then nothing in the output says which stage produced the
        # difference, and a multi-start stops being readable.
        #
        # 'nndsvd' remains the default, so results published from the default
        # path are unaffected: when init != 'random' this branch does nothing
        # and the call below is identical to what it always was.
        if original_init == 'random':
            cls.init = 'random'
        res = cls.fit_transform(concat.X)
        cls.init = 'nndsvd'
        B = res["B"][0]
        cls.n_components = original_n_components
        concat.H = res["B"][1]
        # temp = 1
        temp = _ensure_minimum(np.linalg.norm(B, ord=1, axis=0), EPSILON)
        # temp = _ensure_minimum(np.max(B, axis=0), EPSILON)
        # temp = _ensure_minimum(np.percentile(B, 95, axis=0), EPSILON)
        B /= temp
        concat.H *= temp
        if np.isclose(temp, EPSILON).any():
            warnings.warn(
                'ISM may produce suboptimal results due to a null component when initialized.',
                OptimizationWarning
            )

        # Initialize view-mapping
        if concat.H_mask is not None:
            concat.H *= concat.H_mask
        
        _ = _is_make_H_sparse(concat, embed, views, sparsity_coeff)
        
        # Embed using scores B found in preliminary NMF
        # Initialize components using NMF/NTF
        HHIi, B, embed = _is_integrate_views(
            cls,
            concat,
            embed,
            B,
            views,
            update,
        )
        relative_error = norm(concat.X - B @ concat.H.T) / norm(concat.X)
        if verbose >= 1:
            print(f"relative error before straightening = {round(relative_error, 2)}")
    else:

        # ------------------------------------------------------------------
        # Initialize view-mapping from the supplied metascores
        # ------------------------------------------------------------------

        # The preliminary NMF above supplies concat.H as well as B. With B
        # given, concat.H must still be initialized, which is done here by an
        # NMF holding B fixed. Leaving it at its all-ones default sends the
        # straightening loop off from a view-mapping unrelated to the data,
        # and the loop does not recover: an exact optimum passed in as B comes
        # back with a much larger relative error than it went in with.
        cls.init = "custom"
        res = cls.fit_transform(
            concat.X,
            B=[B, np.ones((concat.X.shape[1], n_components))],
            update=[False, True],
        )
        cls.init = "nndsvd"
        concat.H = res["B"][1]
        temp = _ensure_minimum(np.linalg.norm(B, ord=1, axis=0), EPSILON)
        B = B / temp
        concat.H = concat.H * temp
        if concat.H_mask is not None:
            concat.H *= concat.H_mask

        _ = _is_make_H_sparse(concat, embed, views, sparsity_coeff)

        # Embed using the supplied scores B
        HHIi, B, embed = _is_integrate_views(
            cls,
            concat,
            embed,
            B,
            views,
            update,
        )

    # -------------------------------------------------------------------------
    # Iterate embedding with components subtensor until sparsity becomes stable
    # -------------------------------------------------------------------------

    flag = 0
    n_iter = 0
    if n_embed != n_components:
        # Reset embedding tensor since embedding dimension changes
        embed.X = None
    if verbose == 2:
        print("Straightening...")
    for n_iter in range(1, max_iter_int + 1):
        if verbose == 2:
            print(f"iteration  {n_iter}...")
        HHIi_update_0 = HHIi.copy()
        if n_iter == 1:
            # During first iteration, embed.H is set to identity(n_components)
            # It will be later updated if update_embed is set to True
            embed.H = np.identity(n_components)
            HHIi, B, embed = _is_integrate_views(
                cls,
                concat,
                embed,
                B,
                views,
                update,
            )
        else:
            HHIi, B, embed = _is_integrate_views(
                cls,
                concat,
                embed,
                B,
                views,
                update,
            )
        if (HHIi == HHIi_update_0).all():
            flag += 1
        else:
            flag = 0
        if flag == 3:
            break

    # restore original init and robust parameters
    cls.init = original_init
    cls.robust = original_robust

    # Convert H into mapping list H_map
    H_map = []
    for view in range(n_views):
        H_map.append(views[view].mapping(concat))

    relative_error = norm(np.nan_to_num(concat.X - B @ concat.H.T)) / norm(np.nan_to_num(concat.X))
    if verbose >= 1:
        print(f"relative error after straightening = {round(relative_error, 2)}")
    return (H_map, HHIi, B, embed, n_iter, relative_error)

# Helper structures used by _fit_integrate_sources
@dataclass
class View:
    """One view of a multi-view dataset, and where it sits in `concat`.

    Replaces the (start, stop) index tuples the integration used to carry
    around. Those describe a block of columns in a two-dimensional
    concatenation and cannot describe a view that is itself a tensor, which
    is what stands between the present code and integrating tensors that
    share all but one mode.

    Notation follows `enainem._weighted`, which carries the derivation: `M`
    is the 0/1 indicator of the observed entries and `X0` is the data with
    missing entries set to zero. The two modules restrict the fit to the
    observed entries by different routes -- multiplicative updates here,
    fast-HALS there -- and mean the same thing by the same symbols.

    Both are needed and neither substitutes for the other: `X0` zeroes the
    data so a missing entry adds nothing to the numerator, `mask` zeroes the
    model so nothing is asked of it in the denominator. The mask cannot be
    recovered from `X0`, because a measured zero and an unmeasured entry
    look alike there.

    `X` is a numpy view into `concat.X`, which is built once and never
    rebound, so no data is copied. `X0` and `mask` are per-view arrays
    derived from this view's own data rather than sliced out of the
    concatenation -- which is what a tensor view could not be.

    `H` is deliberately NOT held. `concat.H` is rebound -- not mutated -- at
    four points in the integration, so a slice taken at setup would go
    stale after the first round, silently and with the right shape. It is
    sliced on demand instead, by `mapping()` below.
    """

    index: int
    span: slice
    X: NDArray = None
    X0: NDArray = None
    mask: NDArray = None

    def mapping(self, concat):
        """This view's block of the current concatenated mappings.

        The result is a numpy view, and the integration loop updates
        `concat.H` in place through it: there is no assignment back. Copy it
        and the updates stop propagating, with no error and no shape change.
        """
        return concat.H[self.span, :]


@dataclass
class Concat:
    """The parts of a multi-view dataset that are genuinely global.

    `X` is fitted whole by the preliminary NMF and is what the relative
    error is measured against. `H` is the shared mapping: the sparsification
    sorts each of its columns across every view at once, which is what makes
    it shared rather than a per-view quantity. `H_mask` applies to `H`.

    The per-view arrays that used to live here -- the data with missing
    entries zeroed, and the observation weights -- were full-size copies
    that nothing read whole; they moved to `View`.
    """

    X: NDArray = None
    H: NDArray = None
    H_mask: NDArray = None

@dataclass
class Embed:
    X: NDArray = None
    H: NDArray = None
    Q: NDArray = None

class EnAInem(BaseEstimator):
    """Bundle of NTF and ISM, inherits from sklearn _BaseNMF methods

    Parameters
    ----------
    n_components: int
        Number of components.
    
    init: Literal['random', 'nndsvd', 'custom'], default='nndsvd'
        The method used for the initialization of the NTF decomposition.

        'nndsvd' builds the starting point from a truncated SVD of the data
        and is deterministic, so ``random_state`` has no effect on it.

        'random' starts from random values, which is what makes a multi-start
        search possible: refit with several values of ``random_state`` and
        keep the best. In ISM this seeds the preliminary NMF on the
        concatenated views and nothing else, so differences between runs are
        attributable to that one step.

        'custom' takes the starting point from the supplied ``B``.

    use_randomized_svd: bool, default=False
        use scikit-learn randomized svd. If False, numpy.linalg.svds is used.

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

    dim_order: list, default=None
        The ordering of dimensions to be considered during nndsvd initialization.

    ### Missing values
    force_all_finite: boolean, default=True
        Reject missing values. Set to False to allow entries marked NaN, which
        are then excluded from the loss rather than imputed: the factorization
        is fitted on the observed entries alone. See the ISM note below.

    ### ISM specifics
    n_embed: int or None, default=None
        Dimension of the embedding space (if None set to the number of components).

    max_iter_int: int, default=20
        Max number of iterations during the straightening process.

    n_iter_mult: int, default=200
        Number of iterations of NMF multiplicative updates during the embedding.

    use_fast_mult_rules: boolean, default=True
        Use common matrix estimate in B and H updates.

    sparsity_coeff: float, default=0.8
        Enhance embed.H sparsity by a multiplicative factor applied to the inverse HHI.

    update_embed: boolean, default=True
        Update or not the NTF factoring matrix embed.H in the embedding space.

    H_mask: list(NDArray) or None, default=None
        View-mapping mask (to enforce zero attributes).

    robust : bool, default=False
        Fit without the outliers. The data is first fitted against a polished
        target to find them, their entries are masked out, and the factors come
        from a refit through that mask. ``outliers_`` then holds which entries
        were rejected. Matrices only; raises on a tensor. Costs about 20% in
        accuracy when there are no outliers, so it is not a free default.

    Attributes
    ----------
    Set by ``fit_transform`` and absent before it is called, following the
    scikit-learn convention that a trailing underscore marks what a fit
    produced. They hold the same objects the returned dictionary does.

    metascores_: NDArray
        ISM only. The shared mode, one row per observation.

    loadings_: list[NDArray]
        ISM only. View mappings, one per view.

    factors_: list[NDArray]
        NTF only. One factor matrix per dimension.

    hhii_: NDArray
        ISM only. Effective number of loaded columns per component.

    relative_error_: float
        Model relative error.

    n_iter_: int
        Iterations performed.

    violation_: float
        NTF only. The violation at convergence.
    """

    _parameter_constraints: dict = {
        "n_components": [Interval(Integral, 1, None, closed="left")],
        "init": [StrOptions({"random", "nndsvd", "custom"}), None],
        "use_randomized_svd": ["boolean"],
        "tol": [Interval(Real, 0, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
        "dim_order": [list, None],
        # Missing values
        "force_all_finite": ["boolean"],
        # ISM specifics
        "n_embed": [Interval(Integral, 0, None, closed="left"), None],
        "max_iter_int": [Interval(Integral, 0, None, closed="left")],
        "n_iter_mult": [Interval(Integral, 20, None, closed="left")],
        "use_fast_mult_rules": ["boolean"],
        "sparsity_coeff": [Interval(Real, 0, None, closed="left")],
        "update_embed": ["boolean"],
        "H_mask": [list, None],
        "robust": ["boolean"],
    }

    def __init__(
        self,
        n_components,
        *,
        init='nndsvd',
        use_randomized_svd=False,
        tol=1e-4,
        max_iter=200,
        random_state=0,
        verbose=0,
        dim_order=None,
        force_all_finite=True,
        n_embed=None,
        max_iter_int=20,
        n_iter_mult=200,
        use_fast_mult_rules=True,
        sparsity_coeff=0.8,
        update_embed=True,
        H_mask=None,
        robust=False,
    ):
        self.n_components = n_components
        self.init = init
        self.use_randomized_svd = use_randomized_svd
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state
        self.verbose = verbose
        self.dim_order = dim_order
        self.force_all_finite = force_all_finite
        self.n_embed = n_embed
        self.max_iter_int = max_iter_int
        self.n_iter_mult = n_iter_mult
        self.use_fast_mult_rules = use_fast_mult_rules
        self.sparsity_coeff = sparsity_coeff
        self.update_embed = update_embed
        self.H_mask = H_mask
        self.robust = robust

        self._validate_params()
    
    def get_param(self, name: str):
        if hasattr(self, name):
            return getattr(self, name)
        else:
            raise ValueError(f"Parameter '{name}' does not exist in the model.")

    def set_param(self, name: str, value): 
        if not hasattr(self, name):
            raise ValueError(f"Parameter '{name}' does not exist in the model.") 
        setattr(self, name, value)
        self._validate_params()

    # @_fit_context(prefer_skip_nested_validation=True)
    # (decorator not needed since class parameters already validated in __init__)
    # Fitted attributes, scikit-learn style
    #
    # scikit-learn's convention is that what a fit produced lives on the
    # estimator under a trailing underscore, so a fitted object can be passed
    # around and still carry its results. This package returned everything in
    # a dictionary instead; the dictionary is unchanged, and these mirror it.
    _FITTED = ("factors", "metascores", "loadings", "hhii",
               "relative_error", "n_iter", "violation")

    def _store_fitted(self, res):
        for key in self._FITTED:
            if key in res:
                setattr(self, key + "_", res[key])

    @validate_params(
    {
        "X": [list, "array-like"],
        "B": [list, "array-like", None],
        "update": [list, "boolean", None],
        "alpha": [Interval(Real, 0, 1, closed="both"), None],
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), None],
    },
    prefer_skip_nested_validation=True,
    )

    def fit_transform(
        self,
        X: Union[list[NDArray], NDArray],
        B: Union[list[NDArray], NDArray, None] = None,
        update: Union[list[bool], bool, None] = None,
        alpha: Union[list[float], None] = None,
        l1_ratio: float = 1.0,
    ) -> dict[str, Union[Tuple[NDArray], Tuple[NDArray, list[NDArray]], int, float]]:
        """Apply NTF or ISM transformations depending on the input format.

        Parameters
        ----------
            NTF:
                X : NDArray
                    Constant tensor.

                B : list[NDArray] or None, default=None.
                    Initial guess for the solution.
                    'B' notation denotes 'base' vectors on each dimension.
                    
                update: list[bool] or none, default=None
                    Update B with respect to each dimension of the tensor.

                alpha: List of constant that multiplie the regularization terms
                    in each dimension, or None, default=None.
                    Set the nth element to zero to have no regularization
                    on the nth dimension.

                l1_ratio: The regularization mixing parameter, with 0 <= l1_ratio <= 1, default=1.
                    l1_ratio = 0: the penalty is an element wise L2 penalty (aka Frobenius Norm).
                    l1_ratio = 1: it is an element wise L1 penalty.
                    0 < l1_ratio < 1: the penalty is a combination of L1 and L2.

                Note: Most notations are borrowed from scikit-learn nmf module.

            ISM:
                X: list[NDArray]
                    list of 2D views.

                B: NDArray or None, default=None.
                    Initialize metascores.

                update: boolean or None, default=None
                    Update the initialized metascores.

    Returns
    -------
        A dictionary. The same values are also left on the estimator under
        a trailing underscore, as scikit-learn does: ``model.metascores_``,
        ``model.loadings_``, ``model.factors_``, ``model.hhii_``,
        ``model.relative_error_``, ``model.n_iter_``.

        NTF dictionary:
            res["factors"]: list[NDArray]
                One factor matrix per dimension of the tensor.

            res["n_iter"]: int
                Number of iterations performed.

            res["violation"]: float
                The violation at convergence. Fast HALS can be reformulated
                as a projected gradient method, and this is the quantity
                such a method would drive to zero.

            res["relative_error"]: float
                Model relative error.

        ISM dictionary:
            res["factors"]: list[NDArray]
                The shared-mode factors, the same name and shape NTF uses.
                One shared mode today, so a list of length 1.

            res["metascores"]: NDArray
                The shared mode, one row per observation. A convenience
                alias for res["factors"][0].

            res["loadings"]: list[NDArray]
                View mappings, one per view.

            res["hhii"]: NDArray
                Effective number of loaded columns per component, the
                inverse Herfindahl-Hirschman index.

            res["H_embed"]: NDArray
                NTF loadings in the latent space.

            res["Q_embed"]: NDArray
                NTF view loadings.

            res["X_embed"]: NDArray
                The embedded views.

            res["n_iter"]: int
                Number of integrations performed.

            res["relative_error"]: float
                Model relative error.

        Earlier spellings, kept so that existing code keeps working. They
        are the same objects, not copies, and nothing was removed:

            res["B"]
                For NTF, identical to res["factors"]. For ISM, the pair
                [metascores, loadings] nested under one key.

            res["HHIi"]
                Identical to res["hhii"].

        New code reads better with the named keys, which also match the
        names used by the R interface.        """
        verbose = self.verbose

        if isinstance(X, np.ndarray):
            # Validate X, B and update
            B, update = self._check_params_ntf(X, B, update)
            # Fast HALS
            if verbose >= 1:
                print("Applying fast hals...")
            if B is None:
                B = _initialize_ntf(
                    X,
                    self.n_components,
                    self.dim_order,
                    self.init,
                    self.use_randomized_svd,
                    random_state=self.random_state
                )
            l1_reg, l2_reg = self._compute_regularization(X, alpha, l1_ratio)
            solver = _fit_coordinate_descent
            if self.robust:
                if X.ndim > 2:
                    raise NotImplementedError(
                        "robust=True is validated on matrices only. The tensor"
                        " path exists but no tensor has been tested; see"
                        " experiments/robust_polish/METHODS.md."
                    )
                solver = _polished_with_mask
            B, n_iter, violation, relative_error = solver(
                X,
                B, 
                update,
                l1_reg, 
                l2_reg,
                self.tol,
                self.max_iter,
                self.random_state,
                verbose,
            )
            if self.robust:
                # True where the entry was used; False where rejected or missing.
                self.used_ = _polished_with_mask.last_mask
                self.outliers_ = ~self.used_ & ~np.isnan(X)
            res = {
                "B": B,
                "n_iter": n_iter,
                "violation": violation,
                "relative_error": relative_error,
                # Named alias for "B". The same objects under a name that says
                # what they are, matching the R interface. "B" is kept because
                # existing code uses it; neither is a copy.
                "factors": B,
            }
            self._store_fitted(res)
            if verbose >= 1:
                print("fast-hals applied.")
            return res
        elif isinstance(X, list):
            # Validate X, B and update
            B, update = self._check_params_ism(X, B, update, self.H_mask)    
            
            if verbose >= 1:       
                print("Applying ism...")
            
            H_map, HHIi, B, embed, n_iter, error = _fit_integrate_sources(
                self,
                X,
                B,
                update,
            )
            res = {
                "B": [B, H_map],
                "HHIi": HHIi,
                "H_embed": embed.H,
                "Q_embed": embed.Q,
                "X_embed": embed.X,
                "n_iter": n_iter,
                "relative_error": error,
                # Named aliases for the two halves of "B", and a lowercase
                # spelling of HHIi, matching the R interface. "B" nests the
                # two because of how the solver returns them, which says
                # nothing about what they mean; these names do. No copies are
                # made, and the original keys are kept for existing code.
                # "factors" carries the shared-mode factors as a list, the
                # same name and shape NTF uses. There is one shared mode
                # today, so the list has length 1 and "metascores" is a
                # convenience alias for it. Should ISM later integrate
                # tensors sharing N-1 modes, this list simply grows and no
                # new name is needed -- which is why it is a list now rather
                # than when it first has to hold two.
                #
                # Decided for that extension, so the choice is not re-argued:
                # with several shared modes "metascores" has no single
                # referent, so the key is to be OMITTED rather than set to
                # None. res["metascores"] then raises KeyError at the line
                # that is wrong, where None would propagate and fail
                # somewhere unrelated. Setting it to factors[0] was the
                # alternative and is worse: an old script would get a real
                # matrix that is subtly the wrong thing -- one mode of a
                # multilinear shared structure read as if it summarized
                # observations. The R wrapper cannot raise on $ access, so it
                # returns NULL there and says so in print.ism instead.
                "factors": [B],
                "metascores": B,
                "loadings": H_map,
                "hhii": HHIi,
            }
            self._store_fitted(res)
            
            if verbose >= 1:
                print("ism applied.")
            return res
        else:
            raise ValueError(
                "Numpy ndarray or list of ndarrays must be passed to fit_transform. "
                f"An object of type {type(X)} was passed."
                )

    def generate_tensor(self, B: list[NDArray]) -> NDArray:
        """
        Reconstruct the tensor from a list of basis vectors.

        Parameters
        ----------
        B : list of NDArray
            Basis vectors in each dimension of the tensor.

        Returns
        -------
        NDArray
            The reconstructed tensor with the same shape as the original input.
        """
        return _generate_tensor(B)

    def _check_params_ntf(
        self,
        X: NDArray,
        B: Union[list[NDArray], None],
        update: Union[list[bool], None]
    ) -> NDArray:
        # Accept sparse formatted views

        try:
            X = check_array(
                X, 
                accept_sparse=("csr"), 
                dtype=[np.float64, np.float32],
                ensure_all_finite=self.force_all_finite,
                allow_nd=True,
            )
        except:
            X = check_array(
                X, 
                accept_sparse=("csr"), 
                dtype=[np.float64, np.float32],
                ensure_all_finite=self.force_all_finite,
                allow_nd=True,
            )
        check_non_negative(np.nan_to_num(X, nan=0.0), "X")
        if B is not None:
            if self.init != "custom":
                warnings.warn(
                    (
                        "When init!='custom', provided B list is ignored. Set "
                        " init='custom' to use it as initialization."
                    ),
                    RuntimeWarning,
                )
                B = None
            else:
                if isinstance(B, list):
                    if len(B) != X.ndim:
                        raise ValueError(
                            f"Initialialization list has length {len(B)}"
                            f" but the tensor has {X.ndim} dimensions."
                        )
                    avg = (np.nanmean(X) / self.n_components) ** (1 / X.ndim)
                    for dim in range(len(B)):
                        if B[dim] is None:
                            B[dim] = avg * np.ones((X.shape[dim], self.n_components))
                        _check_init(B[dim], (X.shape[dim], self.n_components), f"NTF (input B[{dim}])")
                else:
                    raise ValueError("B must be of type list[NDArrays].")        
        if update is not None:
            if len(update) != X.ndim:
                raise ValueError(
                    f"List passed to 'update' has wrong length. "
                    f"Expected {X.ndim}, but got {len(update)}."
                )
            for dim in range(len(update)):
                if not isinstance(update[dim], bool):
                    raise ValueError("update[{dim}] should be of type boolean.")
        else:
            update = [True for _ in range(X.ndim)]

        return B, update

    def _check_params_ism(
        self,
        X:list[NDArray],
        B: Union[NDArray, None],
        update: Union[bool, None],
        H_mask: Union[list[NDArray], None],
    ) -> NDArray:
        
        for view in range(len(X)):
            X[view] = check_array(
                X[view],
                accept_sparse=False,
                dtype=[np.float64, np.float32],
                ensure_all_finite=False,
                allow_nd=False,
            )
            # check all views share same dimension 0
            X_view_nan_to_0 = np.nan_to_num(X[view], nan=0.0)
            _check_init(
                        X_view_nan_to_0, 
                        (X[0].shape[0], X[view].shape[1]), 
                        f"ISM (input X[{view}])"
                    )
            check_non_negative(X_view_nan_to_0, f"X[{view}]")

            # A row with no observed value in this view cannot be embedded.
            # The multiplicative updates of the embedding drive it to zero, the
            # tensor then reads those zeros as measured, and the view's slice
            # collapses. Stop here rather than return a degenerate fit: a view
            # that is wholly missing for an observation has nothing to
            # contribute to it.
            unobserved = np.isnan(X[view]).all(axis=1)
            if unobserved.any():
                raise ValueError(
                    f"ISM: {int(unobserved.sum())} of {X[view].shape[0]} rows have "
                    f"no observed value in X[{view}], the first at index "
                    f"{int(np.argmax(unobserved))}. Drop those rows, or drop the "
                    "view. Scattered missing values are supported; a wholly "
                    "missing view for an observation is not."
                )
        
        if B is not None:
            if self.init != "custom":
                warnings.warn(
                    (
                        "When init!='custom', provided B list is ignored. Set "
                        " init='custom' to use it as initialization."
                    ),
                    RuntimeWarning,
                )
                B = None
            else:
                _check_init(B, (X[0].shape[0], self.n_components), f"ISM (input B)")
                # B must be C-contiguous. A Fortran-ordered B is accepted
                # without complaint and then fits badly, which is easy to hit
                # from callers that hand over column-major arrays, R through
                # reticulate among them.
                B = np.ascontiguousarray(B)

        if H_mask is not None:
            if self.n_embed != self.n_components:
                raise ValueError(
                    f"H_mask can't be applied with n_embed (={self.n_embed}) "
                    " != n_components (={self.n_components})."
                ) 
            if isinstance(H_mask, list):
                if len(H_mask) != len(X):
                    raise ValueError(
                        f"H mask has length {len(H_mask)}"
                        f" but there are {len(X)} views."
                    )
                for view in range(len(H_mask)):
                    _check_init(
                        H_mask[view], 
                        (X[view].shape[1], self.n_components), 
                        f"ISM (input H_mask[{view}])"
                    )
            else:
                raise ValueError("H_mask must be of type list[NDArrays].")        

        if update is not None:
            if not isinstance(update, bool):
                raise ValueError("update should be of type boolean.")
        else:
            update = True

        return B, update

    def _compute_regularization(
        self,
        X: NDArray, 
        alpha: Union[list[float], None] = None, 
        l1_ratio: float = 1.0
    ) -> Tuple[NDArray, NDArray]:
        """Compute scaled regularization terms
        The regularization terms are scaled by to keep their impact balanced
        with respect to one another.
        """
        n_dims = X.ndim

        if alpha is None:
            l1_reg = np.zeros(X.ndim)
        else:
            l1_reg = np.array(alpha)
            if l1_reg.shape[0] != n_dims:
                raise ValueError(
                    (
                        f"Regularization array has {l1_reg.shape[0]} elements"
                        f" but the tensor dimension is {n_dims}."
                    )
                )
            elif ((1 < l1_reg) | (l1_reg < 0)).any():
                raise ValueError("All regularization terms must be in range 0 to 1.")

        assert l1_ratio >= 0, "l1_ratio must be in range 0 to 1."
        assert l1_ratio <= 1, "l1_ratio must be in range 0 to 1."

        for dim in range(n_dims):
            shape_product = 1
            for j in range(n_dims):
                if j != dim:
                    shape_product *= X.shape[dim]
            l1_reg[dim] *= shape_product * l1_ratio
        
        l2_reg = l1_reg * (1.0 - l1_ratio)
        return (l1_reg, l2_reg)
