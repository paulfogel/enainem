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
# have broken twice. An ImportError or an unexpected TypeError from this region
# after a dependency upgrade almost certainly starts here.
#
# Two things guard it: pyproject.toml caps scikit-learn below 2.0, and the test
# workflow builds against Python 3.10 through 3.13 and records the versions it
# resolved. A release that fails there should be excluded by an explicit bound
# rather than silently tolerated.
#
# Dropping the Cython kernel for the pure-NumPy solver in _weighted.py was
# measured and rejected; see experiments/robust_polish/DECISIONS.md.
# ---------------------------------------------------------------------------
from sklearn.decomposition._nmf import _BaseNMF, _check_init, _update_coordinate_descent

from ._common import (
    EPSILON,
    ConvergenceWarning,
    OptimizationWarning,
    custom_showwarning,
    norm,
    _ensure_minimum,
    _generate_tensor,
    _my_update_coordinate_descent,
    _nan_to_0,
)
from ._init import _SVD_SEED, _initialize_ntf, _nndsvd, _svd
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





# Define a custom showwarning function

# Set the custom showwarning function
warnings.showwarning = custom_showwarning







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

def _ism_integrate_views(
    cls,
    concat: object,
    embed: object,
    B: NDArray,
    views: list["View"],
    update: bool,
) -> Tuple[NDArray]:
    """Run one integration round: embed the views, fit the embedding tensor,
    and map the result back onto the concatenated view-mapping.

    Parameters
    ----------
    concat: object (H used)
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

    HHIi = _ism_make_H_sparse(concat, embed, views, sparsity_coeff)

    # Dot product does not allow for in-place operation, send back updated H
    return (HHIi, B, embed)

def _ism_make_H_sparse(
        concat: object,
        embed: object, 
        views: list["View"],
        sparsity_coeff: float,
    ) -> Tuple[NDArray, NDArray]:
    """Sparsify the concatenated view-mapping, in place.

    ``concat.H`` is MODIFIED: each column is thresholded so that only its
    leading entries survive. The function returns the per-column effective
    count that sets each threshold; it does not return the new H.

    The cut for a column is placed at its k-th largest entry, where k is the
    column's inverse Herfindahl-Hirschman index -- an effective number of
    contributing features, near 1 when one feature dominates and near the
    column length when they contribute equally -- and that value is then
    scaled by ``sparsity_coeff``.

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
        Scales the threshold value, not the count. Below 1 it lowers the bar
        and keeps MORE than the effective count; above 1 it keeps fewer.

    Returns
    -------
    HHIi: NDArray
        Per-component effective number of contributing features, the inverse
        HHI of each column of ``concat.H``.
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



def _ism_view_indexes(view_widths):
    indexes = []
    start_index = 0

    for width in view_widths:
        end_index = start_index + width
        indexes.append((start_index, end_index))
        start_index = end_index
    
    return indexes

def _ism_setup(
        X: list[NDArray], 
        H_mask: Union[list[NDArray], None],
        n_components: int,
    ) -> Tuple[Union[list[NDArray], int, list[(int,int)]]]:
    """Build the concatenated arrays and the per-view objects ISM fits on.

    Returns the four in this order: ``concat``, ``embed``, ``views``,
    ``n_views``.

    Parameters
    ----------
    X: list[NDArray]
        List of views.

    H_mask: list[NDArray] | None=None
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
        embed.H: NDArray
            NTF loadings in latent space.

        embed.Q: NDArray
            View loadings in embedding space.

        embed.X: NDArray
            The embedded views.

        All three are None at this point; the integration fills them.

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

    view_ind = _ism_view_indexes([X[view].shape[1] for view in range(len(X))])
    n_views = len(X)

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
    
    concat, embed, views, n_views = _ism_setup(X, H_mask, n_components)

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
    # Polishing the preliminary NMF was tried and does not pay: scored on the
    # entries the detector keeps it ties the unpolished fit, while moving the
    # published figure because a robust fit is then scored on entries it was
    # told to ignore. See experiments/robust_polish/DECISIONS.md.
    original_robust = cls.robust
    if cls.robust:
        warnings.warn(
            "robust=True is not applied to ISM: outlier resistance is"
            " implemented for a single matrix, and polishing ISM's preliminary"
            " NMF was measured to gain nothing. This fit is not"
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
        
        _ = _ism_make_H_sparse(concat, embed, views, sparsity_coeff)
        
        # Embed using scores B found in preliminary NMF
        # Initialize components using NMF/NTF
        HHIi, B, embed = _ism_integrate_views(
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

        _ = _ism_make_H_sparse(concat, embed, views, sparsity_coeff)

        # Embed using the supplied scores B
        HHIi, B, embed = _ism_integrate_views(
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
            HHIi, B, embed = _ism_integrate_views(
                cls,
                concat,
                embed,
                B,
                views,
                update,
            )
        else:
            HHIi, B, embed = _ism_integrate_views(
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

    Holds `X`, `X0` and `mask`, but deliberately not `H` -- see the last
    paragraph.

    A view is held as an object rather than as (start, stop) indices into the
    concatenation. Indices describe a block of columns in a two-dimensional
    concatenation and cannot describe a view that is itself a tensor, which is
    what stands between the present code and integrating tensors that share
    all but one mode.

    Notation follows `enainem._weighted`: `M` is the 0/1 indicator of the
    observed entries and `X0` is the data with missing entries set to zero.
    The derivation is in experiments/robust_polish/METHODS.md, section 1. The two modules restrict the fit to the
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
    """Non-negative tensor factorization, and multi-view integration by ISM.

    Fits a non-negative factorization of a single array of any order (NTF),
    or of several views sharing their first mode, which it integrates into
    one set of metascores by the Integrated Sources Model (ISM). The API
    follows scikit-learn's, inheriting from ``_BaseNMF``.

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

        None of the three has any effect under ``robust=True``, which starts
        its detector from a random point and its refit from an SVD of the
        masked data. A robust fit is therefore reproducible only if
        ``random_state`` is pinned; left at None it differs from run to run.

    use_randomized_svd: bool, default=False
        use scikit-learn randomized svd. If False, numpy.linalg.svds is used.

    tol: float, default=1.e-4
        Tolerance of the stopping condition.

    max_iter: int, default=200
        Maximum number of iterations before timing out.

    random_state: int, RandomState instance or None, default=0
        Used when ``init`` == 'random', and always when ``robust=True``, whose
        detector starts from a random point whatever ``init`` says. With
        ``init='nndsvd'`` and ``robust=False`` the fit is deterministic and
        this has no effect.

        **A robust fit is reproducible only if this is pinned to a fixed
        value.** Left at None it varies from run to run, and so do the mask
        and the factors. The default of 0 is already fixed; pass an int of
        your own to vary it deliberately, as for a multi-start search.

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
        were rejected. Matrices only; raises on a tensor.

        Not a free default: on data with no outliers it still trims, costing
        about 20% in accuracy at low rank and considerably more at high rank.
        ``init`` has no effect when this is set; see its entry above.

    target_polish_tau : float, default=1e-2
        Weight below which an entry is treated as an outlier, used only when
        ``robust=True``. About one order of magnitude of usable room: lower
        and corruption that fills whole rows or columns is missed, higher and
        honest entries are condemned. Raise it towards 5e-2 if a *sparse*
        matrix is heavily contaminated line-wise, which the default can miss;
        expect more honest entries to be discarded in exchange.

    n_restarts : int, default=1
        Refits to run when ``robust=True``, keeping the one that fits the kept
        entries best. The refit is a non-convex problem and can land in a poor
        local optimum even when detection is perfect: over 40 replicates the
        worst case came out 14 times worse than the median, and more iteration
        does not escape it. Five restarts remove that, at about 2.4x the cost
        of the whole call on a problem the size of the PMC study. Left at 1,
        nothing changes.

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
        "target_polish_tau": [Interval(Real, 0, 1, closed="neither")],
        "n_restarts": [Interval(Integral, 1, None, closed="left")],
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
        target_polish_tau=1e-2,
        n_restarts=1,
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
        self.target_polish_tau = target_polish_tau
        self.n_restarts = n_restarts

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

            B : list[NDArray] or None, default=None
                Initial guess for the solution: one factor matrix per mode,
                each of shape (dim, n_components).

            update: list[bool] or None, default=None
                Update B with respect to each dimension of the tensor.

            alpha: list[float] or None, default=None
                Constants multiplying the regularization terms, one per mode.
                Set the nth element to zero for no regularization on the nth
                mode.

            l1_ratio: float, default=1
                Regularization mixing parameter, 0 <= l1_ratio <= 1. At 0 the
                penalty is element-wise L2 (Frobenius); at 1 it is
                element-wise L1; between, a combination.

            Note: Most notations are borrowed from scikit-learn nmf module.

        ISM:
            X: list[NDArray]
                list of 2D views.

            B: NDArray or None, default=None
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
                # robust=True discards this start for every updatable mode, so
                # computing an SVD here would be pure waste; the cheap random
                # start carries the shapes the solver reads off it.
                init = "random" if self.robust and X.ndim == 2 else self.init
                B = _initialize_ntf(
                    X,
                    self.n_components,
                    self.dim_order,
                    init,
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
                if self.init == "custom":
                    warnings.warn(
                        "robust=True ignores init: the detector starts from a"
                        " random point and the refit from an SVD of the masked"
                        " data, so the B supplied with init='custom' is"
                        " discarded for every updatable mode.",
                        UserWarning,
                        stacklevel=2,
                    )
            extra = (
                {"target_polish_tau": self.target_polish_tau,
                 "n_restarts": self.n_restarts}
                if self.robust else {}
            )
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
                **extra,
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
