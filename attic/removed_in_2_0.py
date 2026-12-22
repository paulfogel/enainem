"""Code removed from enainem at version 2.0.0, kept for reference.

This file is NOT part of the package. It lives outside ``enainem/`` and is
never imported. It is here so that the ideas are not lost with the repository
history, and so that anything worth reviving can be read in its original form
rather than reconstructed.

What is here, and why it went
-----------------------------
**Random completions** (``_fit_integrate_completions`` and its helpers), the
former answer to missing values, together with the branch of ``fit_transform``
that dispatched to it and the notebook guard that disabled its parallelism.

It was removed because it was measured to be an expensive way of computing
mean imputation, and because the weighted solver in ``enainem/_weighted.py``
supersedes it. On a 200 x 30 problem at rank 4 with 30% of entries missing,
held-out NRMSE was 0.598 and 0.559 for the "ism" integrator at 5 and 20
completions, 0.610 and 0.556 for "nmf", 0.584 and 0.559 for "mean" -- against
0.562 for a single ordinary fit on mean-filled data, and 0.009 for the
weighted solver. That the integrator makes no difference, and that raising the
number of completions converges onto the mean-fill figure from above, both
follow from the construction: the completions share their observed entries and
differ only in random draws at the missing ones, so averaging over them
approaches the observed marginal's mean. Multiple imputation would have
justified itself through the spread across completions, but the code returned
a single integrated point estimate.

What is NOT here
----------------
Target Polish was not removed. It was disentangled from the ordinary solver
and now lives in ``enainem/_polish.py`` as a solver of its own, with tests. It
is not reachable from ``EnAInem`` pending validation, but it is maintained
rather than shelved.
"""

# ========================================================================
# Random completions: the former missing-value path
# ========================================================================

def _ic_complete_with_random_values(X, rng):
    """Complete missing values with values drawn at random from the array."""

    # Flatten the array
    flat_X = X.flatten().astype(float)
    
    # Identify non-missing (non-NaN) values
    non_nan_values = flat_X[~np.isnan(flat_X)]
    
    # Identify indices of missing (NaN) values
    nan_indices = np.where(np.isnan(flat_X))[0]
    
    # Randomly select non-missing values to replace NaNs
    replacement_values = rng.choice(non_nan_values, size=nan_indices.size, replace=True)
    
    # Replace NaNs with the selected non-missing values
    flat_X[nan_indices] = replacement_values
    
    # Reshape the array back to its original shape
    X_comp = flat_X.reshape(X.shape)
    return X_comp

def _ic_parallel_fit(args):
    """Parallelize multiple fit_transform's from within fit_irc."""
    cls, completion, X_comp, B_init, update, alpha, l1_ratio = args
    res = cls.fit_transform(
        X_comp,
        B=B_init,
        update=update,
        alpha=alpha,
        l1_ratio=l1_ratio,
    )
    B = res['B']
    relative_error = res["relative_error"]
    if cls.verbose >= 1:
        print(f"relative error = {relative_error}")
    return (completion, B, relative_error)

def _ic_parallel_fit_wrapper(list_args, optimal_workers):
    with concurrent.futures.ProcessPoolExecutor(max_workers=optimal_workers) as executor:
        results = list(executor.map(_ic_parallel_fit, list_args))

    return results

def _fit_integrate_completions(
        cls: object,
        X: Union[list[NDArray], NDArray],
        B: Union[list[NDArray], None],
        update: Union[list[bool], None],
        alpha: Union[list[float], None],
        l1_ratio: float = 1.0,
    ) -> Tuple[list[NDArray], float]:
    """Integrate Random Completions (IRC) to handle missing values.

    Parameters
    ----------
    X : NDArray
        Constant tensor.

    B : list[NDArray]
        Initial guess for the solution.

    update : list of booleans, default=True
        update[dim] set to True  B[dim] be estimated from initial guesses.
    
    alpha: float, constant that multiplies the regularization terms in each dimension.
        Set the nth element to zero to have no regularization
        on the nth dimension.

    l1_ratio: float, the regularization mixing parameter, with 0 <= l1_ratio <= 1.
        l1_ratio = 0: the penalty is an element wise L2 penalty (aka Frobenius Norm).
        l1_ratio = 1: it is an element wise L1 penalty.
        0 < l1_ratio < 1: the penalty is a combination of L1 and L2.
    
    Returns
    -------

    Approach
    --------
        1- Perform random completions
        2- Apply fast-hals on each completion
        3- Integrate solutions using ism, ntf or mean
    """
    verbose = cls.verbose
    n_dims = X.ndim
    num_cores = os.cpu_count()
    optimal_workers = min(32, num_cores + 0)

    # Loop to factorize completed tensors
    rng = check_random_state(cls.random_state)
    X_comp_list = []
    X_comp_list.extend(_ic_complete_with_random_values(X, rng) for _ in range(cls.n_completions))

    if not cls.irc_parallel_fit_1:
        B_list = []
        for completion in range(cls.n_completions):
            res = cls.fit_transform(
                X_comp_list[completion],
                B=B,
                update=update, 
                alpha=alpha, 
                l1_ratio=l1_ratio,
            )
            relative_error = res["relative_error"]
            res_B = res['B']
            B_list.append(res_B[0])
            if verbose >= 1:
                print(f"relative error = {relative_error}")
    else:
        warnings.warn("Starting parallel processing (1)...", UserWarning)                                         
        list_args = [(cls, completion, X_comp_list[completion], B, update, alpha, l1_ratio) 
                                for completion in range(cls.n_completions)]
        results = _ic_parallel_fit_wrapper(list_args, optimal_workers)
        B_list = [None] * cls.n_completions
        for completion, res_B, relative_error in results:
            # B_list[completion] = normalize(res_B[0], axis=0, copy=False)
            B_list[completion] = res_B[0]
            
    # Integration
    # Inhibate verbose, dim_order and target_polish during integration
    original_verbose = cls.verbose
    cls.verbose = 0
    original_order_dim = cls.dim_order
    cls.dim_order = None
    original_dynamic_target = cls.target_polish
    cls.target_polish = None
    if cls.integrator == "ism":
        # Run ISM on B_list
        if verbose >= 1:
            print("Applying ism...")
        res = cls.fit_transform(B_list)
        W = res['B'][0]
        relative_error = res["relative_error"]
    elif cls.integrator == "nmf":
        # Alternatively run NMF on concatenated B_list
        W_concat = np.concatenate(B_list, axis=1)
        res = cls.fit_transform(W_concat)
        W = res['B'][0]
        relative_error = res["relative_error"]
    elif cls.integrator == "mean":
        W = sum(B_list[completion] for completion in range(cls.n_completions)) / cls.n_completions

    # Restore original class parameters
    cls.verbose = original_verbose
    cls.dim_order = original_order_dim
    cls.target_polish = original_dynamic_target
    if cls.verbose >= 1 and cls.integrator != "mean":
        print(f"relative error = {relative_error}")
        print(f"{cls.integrator} applied.")

    # Loop this time using fixed ISM W
    original_init_mode = cls.init
    cls.init = "custom"
    B = [np.zeros_like(res_B[dim]) for dim in range(n_dims)]
    avg = (np.nanmean(X) / (W.mean() * cls.n_components))**(1 / (n_dims-1))
    # avg = 1
    B_init = [avg * np.ones_like(res_B[dim]) for dim in range(n_dims)]
    B_init[0] = W
    # Send a copy of B_init to fit_transform to preserve B_init 
    B_init_copy = copy.deepcopy(B_init)
    update_2 = [False] + [update[dim] for dim in range(1, n_dims)]

    if not cls.irc_parallel_fit_2:
        for completion in range(cls.n_completions):
            # Send a copy of B_init to preserve argument to fit_transform
            res = cls.fit_transform(
                X_comp_list[completion], 
                B = B_init_copy,
                update=update_2,
                alpha=alpha,
                l1_ratio=l1_ratio,
            )
            for dim in range(n_dims):
                B[dim] += res['B'][dim]
            relative_error = res["relative_error"]
            if verbose >= 1:
                print(f"completion = {completion}; relative error = {relative_error}")
    else:
        warnings.warn("Starting parallel processing (2)...", UserWarning) 
        # Send a copy of B_init to preserve argument to fit_transform
        list_args = [
            (cls, completion, X_comp_list[completion], B_init_copy, update_2, alpha, l1_ratio) 
            for completion in range(cls.n_completions)
        ]
        results = _ic_parallel_fit_wrapper(list_args, optimal_workers)
        if verbose >= 1:
            print("Finished parallel processing (2).")
        for completion, res_B, relative_error in results:
            for dim in range(n_dims):
                B[dim] += res_B[dim]
            if verbose >= 1:
                print(f"completion = {completion}; relative error = {relative_error}")

    for dim in range(n_dims):
        B[dim] /= cls.n_completions

    cls.init = original_init_mode

    # Calculate relative error (wrt last random completion only)
    X_hat = _generate_tensor(B)
    E = X - X_hat
    relative_error = norm(np.nan_to_num(E)) / norm(np.nan_to_num(X))
    return (B, relative_error)


# ========================================================================
# The branch in fit_transform that dispatched to it
# ========================================================================

# Excerpt from the middle of a function, so it is commented out to keep
# this file parseable; it was never top-level code.
#
#             else:
#                 warnings.warn('Applying random completions due to missing values in X.', UserWarning)
#                 if verbose >= 1:
#                     print("Applying random completions with fast-hals...")
#                 B, relative_error = _fit_integrate_completions(
#                     self,
#                     X, 
#                     B, 
#                     update, 
#                     alpha, 
#                     l1_ratio,
#                 )
#                 res = {
#                     "B": B,
#                     "n_iter": np.nan,
#                     "violation": np.nan,
#                     "relative_error": relative_error
#                 }
#                 if verbose >= 1:
#                     print(f"fast-hals applied with {self.n_completions} random completions.")
#                 return res


# ========================================================================
# The notebook parallelism guard
# ========================================================================

def _running_in_notebook():
    try:
        from IPython import get_ipython
        if 'IPKernelApp' not in get_ipython().config:
            raise ImportError("console")
    except (ImportError, AttributeError):
        return False
    return True


# ========================================================================
# The L1 robust loss, removed from Target Polish at 2.0.0
# ========================================================================
#
# Measured to have no effect at all: it tracked the unpolished solver to four
# significant figures both against 40 scattered outliers (5.3534 against
# 5.3541) and against 3 wholly corrupted columns (0.8507 against 0.8507),
# while CIM reached 0.0086 and 0.2586 on the same two problems.
#
# The suspected cause is the scale of eps. The weights go as
# 1 / (|E| + eps**2) with eps = X.var() / n_components, so eps**2 is of order
# (X.var() / k)**2; wherever that dominates the residual the weights are
# near-constant and the "polished" target is just the data. That was never
# confirmed, and it is equally possible the test problems are unrepresentative
# of what the loss was meant for. Reviving it means fixing the scaling first
# and demonstrating an effect second.
#
# def _l1_weights(X, B, n_components):
#     residual = X - _generate_tensor(B)
#     eps = X.var() / n_components
#     D = 1 / (np.abs(residual) + eps ** 2)
#     return D / D.max()
