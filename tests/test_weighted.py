"""Tests for factorization with missing values (weighted fast-HALS).

The contract under test: entries marked NaN contribute nothing to the loss, are
never imputed, and the factors recover them about as well as if they had been
observed. Complete data must keep the existing code path untouched, so that
results published before this change still reproduce.
"""

import unittest
import warnings

import numpy as np

from enainem import EnAInem
from enainem import _weighted


def _factors(shape, n_components, seed):
    rng = np.random.default_rng(seed)
    return [np.maximum(rng.exponential(size=(n, n_components)), 0) for n in shape]


def _build(shape, n_components, seed=3, noise=0.02):
    F = _factors(shape, n_components, seed)
    if len(shape) == 2:
        X = np.einsum("ik,jk->ij", *F)
    else:
        X = np.einsum("ik,jk,lk->ijl", *F)
    rng = np.random.default_rng(seed + 1)
    return np.maximum(X + noise * X.mean() * rng.random(shape), 0), F


def _reconstruct(B):
    B = [np.asarray(b) for b in B]
    if len(B) == 2:
        return np.einsum("ik,jk->ij", *B)
    return np.einsum("ik,jk,lk->ijl", *B)


def _nrmse(truth, fitted, where):
    return np.sqrt(((truth[where] - fitted[where]) ** 2).mean()) / truth[where].std()


def _fit(X, n_components, **kw):
    kw.setdefault("force_all_finite", False)
    kw.setdefault("random_state", 0)
    kw.setdefault("max_iter", 300)
    kw.setdefault("verbose", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EnAInem(n_components=n_components, **kw).fit_transform(X)


class TestCompleteDataUnchanged(unittest.TestCase):
    """Complete data must not touch the weighted path."""

    def test_identical_with_and_without_the_force_flag(self):
        X, _ = _build((120, 30), 3)
        a = _fit(X, 3, force_all_finite=True)
        b = _fit(X, 3, force_all_finite=False)
        self.assertAlmostEqual(
            a["relative_error"], b["relative_error"], places=12,
            msg="complete data diverged between the two validation settings",
        )

    def test_nan_is_still_rejected_when_asked_for(self):
        X, _ = _build((60, 20), 3)
        X[0, 0] = np.nan
        with self.assertRaises(ValueError):
            _fit(X, 3, force_all_finite=True)


class TestMissingValuesNMF(unittest.TestCase):

    def test_held_out_entries_are_recovered(self):
        X, _ = _build((300, 40), 4)
        for frac in (0.05, 0.20, 0.40):
            with self.subTest(missing=frac):
                rng = np.random.default_rng(11)
                held = rng.random(X.shape) < frac
                Xn = X.copy()
                Xn[held] = np.nan
                res = _fit(Xn, 4)
                fitted = _reconstruct(res["B"])
                self.assertLess(
                    _nrmse(X, fitted, held), 0.05,
                    msg=f"poor recovery of held-out entries at {frac:.0%} missing",
                )

    def test_no_nan_reaches_the_factors(self):
        X, _ = _build((80, 25), 3)
        rng = np.random.default_rng(5)
        X[rng.random(X.shape) < 0.25] = np.nan
        for b in _fit(X, 3)["B"]:
            self.assertFalse(np.isnan(np.asarray(b)).any())

    def test_reported_error_ignores_missing_entries(self):
        """A fit on complete data and one on the same data with entries hidden
        should report comparable error, since the hidden ones are not scored."""
        X, _ = _build((200, 30), 3)
        full = _fit(X, 3)["relative_error"]
        rng = np.random.default_rng(7)
        Xn = X.copy()
        Xn[rng.random(X.shape) < 0.15] = np.nan
        self.assertLess(abs(_fit(Xn, 3)["relative_error"] - full), 0.05)

    def test_three_way_tensor(self):
        T, _ = _build((60, 20, 10), 3)
        rng = np.random.default_rng(12)
        held = rng.random(T.shape) < 0.10
        Tn = T.copy()
        Tn[held] = np.nan
        fitted = _reconstruct(_fit(Tn, 3)["B"])
        self.assertLess(_nrmse(T, fitted, held), 0.05)


class TestFormulationsAgree(unittest.TestCase):
    """The sparse-correction and residual forms solve the same problem."""

    def test_same_answer_either_side_of_the_dispatch(self):
        X, _ = _build((100, 30), 3)
        rng = np.random.default_rng(13)
        X[rng.random(X.shape) < 0.10] = np.nan
        original = _weighted.SPARSE_MAX_MISSING
        filled = _weighted.FILLED_MIN_MISSING
        _weighted.FILLED_MIN_MISSING = 1.0            # exact forms only
        try:
            _weighted.SPARSE_MAX_MISSING = 1.0        # force the sparse form
            sparse = _fit(X, 3)["relative_error"]
            _weighted.SPARSE_MAX_MISSING = 0.0        # force the residual form
            residual = _fit(X, 3)["relative_error"]
        finally:
            _weighted.SPARSE_MAX_MISSING = original
            _weighted.FILLED_MIN_MISSING = filled
        self.assertAlmostEqual(sparse, residual, places=10)


class TestMissingValuesISM(unittest.TestCase):

    @staticmethod
    def _views(seed=4, widths=(30, 25), n_rows=200, n_components=4):
        rng = np.random.default_rng(seed)
        B = np.maximum(rng.exponential(size=(n_rows, n_components)), 0)
        out = []
        for w in widths:
            H = np.maximum(rng.exponential(size=(w, n_components)), 0)
            V = B @ H.T
            out.append(np.maximum(V + 0.02 * V.mean() * rng.random(V.shape), 0))
        return out

    def test_scattered_missingness_degrades_gracefully(self):
        views = self._views()
        base = _fit(views, 4)["relative_error"]
        noisy = [v.copy() for v in views]
        rng = np.random.default_rng(6)
        noisy[0][rng.random(noisy[0].shape) < 0.20] = np.nan
        got = _fit(noisy, 4)["relative_error"]
        self.assertLess(got, base + 0.15, "20% missing should not wreck the fit")

    def test_no_nan_reaches_the_ism_output(self):
        views = self._views()
        noisy = [v.copy() for v in views]
        rng = np.random.default_rng(8)
        noisy[1][rng.random(noisy[1].shape) < 0.15] = np.nan
        res = _fit(noisy, 4)
        self.assertFalse(np.isnan(np.asarray(res["B"][0])).any())
        for h in res["B"][1]:
            self.assertFalse(np.isnan(np.asarray(h)).any())

    def test_a_whole_missing_block_is_refused(self):
        """Rows unmeasured in one view are rejected, not silently collapsed.

        The embedding of Unit 3 has no notion of a mask, so such rows would be
        driven to zero, the tensor of Unit 4 would read the zeros as measured,
        and the view's whole slice would collapse -- giving a fit worse than
        mean-filling while reporting a plausible-looking error. A view that is
        wholly missing for an observation has nothing to contribute to it, so
        the fit stops instead.
        """
        views = self._views()
        noisy = [v.copy() for v in views]
        noisy[1][:60, :] = np.nan
        with self.assertRaises(ValueError) as caught:
            _fit(noisy, 4)
        message = str(caught.exception)
        self.assertIn("60 of 200", message)
        self.assertIn("X[1]", message)

    def test_scattered_missingness_is_still_allowed(self):
        """The guard must not catch ordinary scattered missing values."""
        views = self._views()
        noisy = [v.copy() for v in views]
        rng = np.random.default_rng(14)
        noisy[1][rng.random(noisy[1].shape) < 0.30] = np.nan
        self.assertFalse(np.isnan(np.asarray(_fit(noisy, 4)["B"][0])).any())


if __name__ == "__main__":
    unittest.main()


class TestIsmRandomInit(unittest.TestCase):
    """init='random' seeds the preliminary NMF in ISM, and nothing else.

    Before 2.0.1 ISM overwrote ``init`` with 'nndsvd' before the only call
    that would have read it, so a multi-start over ``random_state`` returned
    the same fit every time with no warning. The override is now lifted for
    that one call.
    """

    @staticmethod
    def _views(seed=3):
        rng = np.random.default_rng(seed)
        shared = rng.exponential(size=(120, 5))
        return [shared @ rng.exponential(size=(5, p))
                + 0.4 * rng.random((120, p)) for p in (12, 9, 7)]

    def _errors(self, init, seeds=range(4)):
        X = self._views()
        return [float(EnAInem(n_components=5, init=init, random_state=rs)
                      .fit_transform(X)["relative_error"]) for rs in seeds]

    def test_default_init_ignores_the_seed(self):
        errors = self._errors("nndsvd")
        self.assertEqual(len(set(errors)), 1,
                         f"nndsvd should be deterministic, got {errors}")

    def test_random_init_varies_with_the_seed(self):
        errors = self._errors("random")
        self.assertGreater(max(errors) - min(errors), 1e-6,
                           f"init='random' had no effect, got {errors}")

    def test_a_multi_start_can_beat_the_default(self):
        # Not a claim that it always does -- only that the search is real.
        reference = self._errors("nndsvd")[0]
        best = min(self._errors("random", seeds=range(8)))
        self.assertLess(best, reference)


class TestResultNames(unittest.TestCase):
    """Named keys alongside the originals, and fitted attributes.

    The dictionary 'B' holds a list of factors for NTF and a nested
    [metascores, loadings] for ISM -- one key, two shapes, neither named for
    what it is. The R interface names them; 2.1.0 gives Python the same names
    without removing anything. The aliases are the same objects, not copies.
    """

    @staticmethod
    def _views():
        rng = np.random.default_rng(0)
        shared = rng.exponential(size=(50, 3))
        return [shared @ rng.exponential(size=(3, p))
                + 0.3 * rng.random((50, p)) for p in (7, 5)]

    def test_ism_names_the_two_halves_of_B(self):
        model = EnAInem(n_components=3, n_embed=3)
        res = model.fit_transform(self._views())
        self.assertIs(res["metascores"], res["B"][0])
        self.assertIs(res["loadings"], res["B"][1])
        self.assertIs(res["hhii"], res["HHIi"])

    def test_ism_factors_is_a_list_of_shared_mode_factors(self):
        # One shared mode today, so length 1. The list shape is deliberate:
        # if ISM later integrates tensors sharing N-1 modes, this grows and
        # no new name is introduced.
        model = EnAInem(n_components=3, n_embed=3)
        res = model.fit_transform(self._views())
        self.assertIsInstance(res["factors"], list)
        self.assertEqual(len(res["factors"]), 1)
        self.assertIs(res["factors"][0], res["metascores"])

    def test_factors_means_the_same_thing_on_both_paths(self):
        rng = np.random.default_rng(2)
        ntf = EnAInem(n_components=2).fit_transform(rng.exponential(size=(15, 6, 4)))
        ism = EnAInem(n_components=3, n_embed=3).fit_transform(self._views())
        # A list of factor matrices in both cases: one per mode for NTF, one
        # per shared mode for ISM.
        for res in (ntf, ism):
            self.assertIsInstance(res["factors"], list)
            self.assertTrue(all(f.ndim == 2 for f in res["factors"]))

    def test_ntf_names_the_factors(self):
        rng = np.random.default_rng(1)
        model = EnAInem(n_components=2)
        res = model.fit_transform(rng.exponential(size=(20, 8, 4)))
        self.assertIs(res["factors"], res["B"])

    def test_the_original_keys_are_untouched(self):
        model = EnAInem(n_components=3, n_embed=3)
        res = model.fit_transform(self._views())
        for key in ("B", "HHIi", "H_embed", "Q_embed", "X_embed",
                    "n_iter", "relative_error"):
            self.assertIn(key, res)

    def test_results_are_also_fitted_attributes(self):
        model = EnAInem(n_components=3, n_embed=3)
        res = model.fit_transform(self._views())
        self.assertIs(model.metascores_, res["metascores"])
        self.assertIs(model.loadings_, res["loadings"])
        self.assertEqual(model.relative_error_, res["relative_error"])

    def test_attributes_are_absent_before_fitting(self):
        # scikit-learn's convention: a trailing underscore means fitted.
        model = EnAInem(n_components=3)
        self.assertFalse(hasattr(model, "metascores_"))


class TestFilledSolver(unittest.TestCase):
    """Above FILLED_MIN_MISSING the fit is made by filling the missing entries."""

    def test_filled_and_exact_agree_when_much_is_missing(self):
        X, _ = _build((100, 30), 3)
        rng = np.random.default_rng(17)
        held = rng.random(X.shape) < 0.30
        Xn = X.copy()
        Xn[held] = np.nan
        filled = _reconstruct(_fit(Xn, 3)["B"])                 # default: filled
        original = _weighted.FILLED_MIN_MISSING
        _weighted.FILLED_MIN_MISSING = 1.0
        try:
            exact = _reconstruct(_fit(Xn, 3)["B"])
        finally:
            _weighted.FILLED_MIN_MISSING = original
        self.assertLess(_nrmse(X, filled, held), 0.05)
        self.assertLess(abs(_nrmse(X, filled, held) - _nrmse(X, exact, held)), 5e-3)
