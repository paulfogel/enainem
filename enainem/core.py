"""
Created on Fri Jan 17 10:10:00 2025

@authors: Paul Fogel & George Luta
@E-mail: paul_fogel@hotmail.com
@Github: https://github.com/paulfogel/enainem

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
    DivergedFitError,
    OptimizationWarning,
    UnverifiedFitError,
    custom_showwarning,
    norm,
    _generate_tensor,
)
from ._hals import _fit_coordinate_descent
from ._holdout import _fit_with_holdout, _fraction
from ._init import _SVD_SEED, _initialize_ntf, _nndsvd, _svd
from ._ism import Concat, Embed, View, _fit_integrate_sources
from ._polish import _fit_polished_coordinate_descent, _fit_verified_polished


def _polished_with_mask(*args, verify=False, holdout=None, cut=None,
                        **kwargs):
    """Run the robust solver and keep what the four-tuple has no room for.

    The mask, the threshold used and, when entries were held out, the error
    on them are stashed here and picked up by ``fit_transform``, on a refused
    fit too.
    """
    info = {}
    try:
        if verify:
            share = {} if not holdout else {"holdout": holdout}
            out = _fit_verified_polished(*args, info=info, cut=cut,
                                         **share, **kwargs)
        else:
            out = _fit_polished_coordinate_descent(*args, return_mask=True,
                                                   info=info, **kwargs)
        mask = out[4]
    except (DivergedFitError, UnverifiedFitError) as error:
        mask = error.keep
        raise
    finally:
        _polished_with_mask.last_mask = locals().get("mask")
        _polished_with_mask.last_tau = info.get("tau")
        _polished_with_mask.last_holdout = info.get("holdout_error")
    return out[:4]


_polished_with_mask.last_mask = None
_polished_with_mask.last_tau = None
_polished_with_mask.last_holdout = None
from ._weighted import _fit_weighted_coordinate_descent





# Define a custom showwarning function

# Set the custom showwarning function
warnings.showwarning = custom_showwarning
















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
    
    init: Literal['nndsvd', 'nndsvda', 'random', 'custom'], default='nndsvd'
        The starting point of the decomposition.

        'nndsvd' builds it from a truncated SVD of the data. About half of
        its entries are zero. Recommended for sparse data. Deterministic.

        'nndsvda' is 'nndsvd' with its zeros filled with the mean of the
        data. Recommended for dense data such as images, where the zeros of
        'nndsvd' give factors that reconstruct as well but separate groups
        of samples less well. Deterministic.

        'random' starts from random values: refit with several values of
        ``random_state`` and keep the best. In ISM this seeds the
        preliminary NMF on the concatenated views and nothing else.

        'custom' takes the starting point from the supplied ``B``.

        Under ``robust=True`` the detector always starts at random, because
        an SVD of the data is shaped by the outliers it is meant to find.
        ``init`` then sets the start of the second-stage fit, on the data
        without the flagged entries. ISM treats 'nndsvda' as 'nndsvd'.

    use_randomized_svd: bool, default=False
        use scikit-learn randomized svd. If False, numpy.linalg.svds is used.

    tol: float, default=1.e-6
        Tolerance of the stopping condition.

    max_iter: int, default=200
        Maximum number of iterations before timing out.

    random_state: int, RandomState instance or None, default=0
        Used when ``init`` == 'random', and always when ``robust=True``, whose
        detector starts from a random point whatever ``init`` says. With
        ``init`` 'nndsvd' or 'nndsvda', ``robust=False`` and ``shuffle=False``
        the fit is deterministic and this has no effect.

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
        were rejected. Raises ``DivergedFitError`` when no refit stays on the
        scale of the data, rather than return factors that cannot be trusted.

        On a sparse array of three modes or more, some fits are poor without
        any sign of it; check them with ``holdout`` and ``holdout_cut``.

        Not a free default: on data with no outliers it still trims, costing
        about 20% in accuracy at low rank and considerably more at high rank.
        The detector starts at random whatever ``init`` says; ``init`` sets
        the start of the second stage.

    holdout : bool or float, default=False
        Hide a share of the observed entries, drawn at random, fit the rest,
        and report in ``holdout_error_`` the relative error on the hidden
        entries; the fit then continues on all entries from where it stands.
        True hides 10%; a number in (0, 0.5] hides that share. The error says
        how well the model predicts entries it has not seen, which also makes
        it a criterion for choosing ``n_components``. It is reported, not
        acted on, unless ``holdout_cut`` is set. A fit on part of the entries
        cannot use the fast algorithm and takes several times longer. NTF
        only.

    holdout_cut : float or None, default=None
        Refuse a fit whose relative error on the hidden entries exceeds this
        value. Requires ``holdout``. Such a fit is tried once more on a
        second random draw of hidden entries, and ``UnverifiedFitError`` is
        raised if that fails too; ``holdout_error_`` holds the error either
        way. None reports the error and refuses nothing.

        The value depends on the data. 0.05 suits data that a sound fit
        reproduces to within a few percent. Otherwise fit once with
        ``holdout=True`` and no cut: ``holdout_error_`` is about what a sound
        fit reaches on entries it has not seen, and the cut belongs somewhat
        above it. Recommended with ``robust=True`` on sparse arrays of three
        modes or more; on a matrix the error on hidden entries separates
        sound fits from poor ones badly.

    target_polish_tau : float or None, default=None
        Weight below which an entry is treated as an outlier, used only when
        ``robust=True``. None means 0.1 for a matrix and 0.01 for an array of
        three modes or more. With ``adaptive_tau=True`` it is the lowest
        value the threshold can take.

        The threshold sets the share of outliers the detector tolerates. An
        entry with residual ``r`` gets the weight ``exp(-r**2 / s2)``, with
        ``s2`` the mean squared residual. If a share ``f`` of the entries are
        outliers with residual ``r`` and the rest fit well, the outliers make
        up the scale themselves, ``s2 = f * r**2``, so their weight is
        ``exp(-1 / f)`` whatever their size. They fall below the threshold
        only if ``f < 1 / log(1 / target_polish_tau)``: about 22% at 0.01 and
        43% at 0.1. Outliers of unequal size are caught at a smaller share,
        the smallest ones slipping through first.

        A higher value tolerates more outliers and sets aside more sound
        entries when there are few. Lower it when outliers are expected to
        be rare, particularly on sparse data fitted at a generous rank.
        Raise it, on an array of three modes or more, when a large share of
        moderate outliers is expected.

    adaptive_tau : bool, default=True
        Raise the threshold above ``target_polish_tau`` when the mask
        concentrates onto whole lines, which is how line-wise corruption
        shows and a fixed threshold misses it. The threshold moves only on
        concentration beyond chance; a line that is then at least 90% flagged
        is flagged whole. ``tau_`` holds the threshold used. Set False for
        the fixed threshold.

    n_restarts : int, default=1
        Refits to run when ``robust=True``, keeping the one that fits the kept
        entries best. The refit is a non-convex problem and can land in a poor
        local optimum even when detection is perfect: over 40 replicates the
        worst case came out 14 times worse than the median, and more iteration
        does not escape it. Five restarts remove that, at about 2.4x the cost
        of the whole call on a sparse 4,900 x 111 matrix. Left at 1,
        nothing changes.

    warn_convergence : bool, default=False
        Warn when a fit stops at ``max_iter`` without reaching ``tol``. Off by
        default because one ISM fit runs many inner fits, most of which stop
        there by design. To check a single fit without it, compare ``n_iter_``
        with ``max_iter``. No other warning is affected.

    shuffle : bool, default=False
        Visit the components in a random order inside the solver, redrawn at
        every sweep, as scikit-learn's NMF does under the same name. The fit
        then depends on ``random_state`` whatever ``init`` is, which is the
        way to see how far a solution depends on the order of its components:
        refit over several seeds and compare.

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
        "init": [StrOptions({"random", "nndsvd", "nndsvda", "custom"}), None],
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
        "holdout": ["boolean", Interval(Real, 0, 0.5, closed="right")],
        "holdout_cut": [Interval(Real, 0, None, closed="neither"), None],
        "target_polish_tau": [Interval(Real, 0, 1, closed="neither"), None],
        "adaptive_tau": ["boolean"],
        "n_restarts": [Interval(Integral, 1, None, closed="left")],
        "warn_convergence": ["boolean"],
        "shuffle": ["boolean"],
    }

    def __init__(
        self,
        n_components,
        *,
        init='nndsvd',
        use_randomized_svd=False,
        tol=1e-6,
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
        holdout=False,
        holdout_cut=None,
        target_polish_tau=None,
        adaptive_tau=True,
        n_restarts=1,
        warn_convergence=False,
        shuffle=False,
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
        self.holdout = holdout
        self.holdout_cut = holdout_cut
        self.target_polish_tau = target_polish_tau
        self.adaptive_tau = adaptive_tau
        self.n_restarts = n_restarts
        self.warn_convergence = warn_convergence
        self.shuffle = shuffle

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
        "alpha": [list, "array-like", None],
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
                Constants multiplying the regularization terms, one per mode,
                each between 0 and 1. Zero leaves a mode unpenalized. When
                only some modes are penalized, the columns of the others are
                held at a fixed length, which is what makes the penalty hold;
                the stopping rule then follows the change of the factors.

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
        if self.warn_convergence:
            return self._fit_transform(X, B, update, alpha, l1_ratio)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return self._fit_transform(X, B, update, alpha, l1_ratio)

    def _fit_transform(self, X, B=None, update=None, alpha=None, l1_ratio=1.0):
        verbose = self.verbose

        if isinstance(X, np.ndarray):
            # Validate X, B and update
            B, update = self._check_params_ntf(X, B, update)
            # Fast HALS
            if verbose >= 1:
                print("Applying fast hals...")
            share = _fraction(self.holdout)
            if self.holdout_cut is not None and not share:
                raise ValueError(
                    "holdout_cut requires holdout: set holdout=True, or the "
                    "share of entries to hide.")
            start = None
            if B is None:
                # The detector of robust=True starts at random whatever init
                # says; this start only carries the shapes it reads. The
                # second stage builds its own start from the masked data.
                init = "random" if self.robust else self.init

                def start(data):
                    return _initialize_ntf(
                        data, self.n_components, self.dim_order, init,
                        self.use_randomized_svd,
                        random_state=self.random_state,
                    )

                # With entries held out, the regular fit builds its start
                # from the data without them, inside the solver.
                if self.robust or not share:
                    B = start(X)
            l1_reg, l2_reg = self._compute_regularization(X, alpha, l1_ratio)
            solver = _fit_coordinate_descent
            if self.robust:
                solver = _polished_with_mask
            extra = {"shuffle": self.shuffle}
            held = {}
            if self.robust:
                # Entries are held out on request, and the fit is refused
                # on their error only when a cut is given.
                extra.update(target_polish_tau=self.target_polish_tau,
                             adaptive_tau=self.adaptive_tau,
                             n_restarts=self.n_restarts,
                             refit_init=self.init or "nndsvd",
                             verify=share > 0, holdout=share,
                             cut=self.holdout_cut)
            elif share:
                solver = _fit_with_holdout
                extra.update(fraction=share, info=held, cut=self.holdout_cut,
                             start=start if B is None else None)
            try:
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
            finally:
                if self.robust and _polished_with_mask.last_mask is not None:
                    # Set on a refused fit too: the mask stands without it.
                    # True where the entry was used; False where rejected or
                    # missing.
                    self.used_ = _polished_with_mask.last_mask
                    self.outliers_ = ~self.used_ & ~np.isnan(X)
                    self.tau_ = _polished_with_mask.last_tau
                    self.holdout_error_ = _polished_with_mask.last_holdout
                    _polished_with_mask.last_mask = None
                if "holdout_error" in held:
                    self.holdout_error_ = held["holdout_error"]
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
            if self.holdout or self.holdout_cut is not None:
                warnings.warn("holdout applies to NTF only and is ignored for"
                              " ISM.", UserWarning, stacklevel=2)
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
            X0_view = np.nan_to_num(X[view], nan=0.0)
            _check_init(
                        X0_view, 
                        (X[0].shape[0], X[view].shape[1]), 
                        f"ISM (input X[{view}])"
                    )
            check_non_negative(X0_view, f"X[{view}]")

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
        """Turn ``alpha`` and ``l1_ratio`` into the solver's L1 and L2 terms.

        The penalty on a mode is scaled by the number of entries each of its
        rows explains, the product of the sizes of the other modes, as
        scikit-learn scales the penalty on W by the number of columns. One
        value of ``alpha`` then means the same strength on every mode.
        """
        n_dims = X.ndim

        if alpha is None:
            return (np.zeros(n_dims), np.zeros(n_dims))

        alpha = np.asarray(alpha, dtype=float)
        if alpha.shape != (n_dims,):
            raise ValueError(
                f"alpha must hold one value per mode: {n_dims} expected,"
                f" {alpha.size} given."
            )
        if ((alpha < 0) | (alpha > 1)).any():
            raise ValueError("All regularization terms must be in range 0 to 1.")
        if not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio must be in range 0 to 1.")

        scale = np.array([X.size / X.shape[dim] for dim in range(n_dims)])
        l1_reg = alpha * scale * l1_ratio
        l2_reg = alpha * scale * (1.0 - l1_ratio)
        return (l1_reg, l2_reg)
