"""The Integrated Sources Model: views, their concatenation, and the fit.

Depends only on ``_common``. ``_fit_integrate_sources`` receives the estimator
as an argument and calls back into it, so nothing here imports ``core``.
"""

import warnings
from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray
from sklearn.utils.extmath import safe_sparse_dot

from ._common import EPSILON, OptimizationWarning, norm, _ensure_minimum, _nan_to_0


def _integrate_views(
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

    HHIi = _sparsify_mapping(concat, embed, views, sparsity_coeff)

    # Dot product does not allow for in-place operation, send back updated H
    return (HHIi, B, embed)


def _sparsify_mapping(
        concat: object,
        embed: object, 
        views: list["View"],
        sparsity_coeff: float,
    ) -> Tuple[NDArray, NDArray]:
    """Scale the concatenated view-mapping by the view loadings Q, then
    sparsify it, in place.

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


def _view_slices(view_widths):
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

    view_ind = _view_slices([X[view].shape[1] for view in range(len(X))])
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
    # outlier-resistant initialization rather than as data exclusion.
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
        
        _ = _sparsify_mapping(concat, embed, views, sparsity_coeff)
        
        # Embed using scores B found in preliminary NMF
        # Initialize components using NMF/NTF
        HHIi, B, embed = _integrate_views(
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

        _ = _sparsify_mapping(concat, embed, views, sparsity_coeff)

        # Embed using the supplied scores B
        HHIi, B, embed = _integrate_views(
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
            HHIi, B, embed = _integrate_views(
                cls,
                concat,
                embed,
                B,
                views,
                update,
            )
        else:
            HHIi, B, embed = _integrate_views(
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
