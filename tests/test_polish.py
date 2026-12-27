"""Tests for Target Polish (``enainem._polish``).

Reachable from ``EnAInem`` as ``robust=True`` since 2.2.0, and still callable
directly, which is what most of these tests do.

What is asserted is what has been measured, by the setup below with its seeds
pinned. On a 120 x 25 problem at rank 3, NRMSE on the entries that were not
corrupted:

    40 entries corrupted at 12 x max     plain 5.0664   robust 0.0064
    3 whole columns corrupted            plain 0.8507   robust 0.0063
    nothing corrupted                    plain 0.0062   robust 0.0086

In both corruption cases the mask contains exactly the corrupted entries: every
outlier flagged, no clean entry flagged.

The tolerances here are deliberately tight. The looser assertions this file
carried before 2.2.0 passed under two different measured sets, which is how the
pre-2.0.1 figures drifted without anything noticing; the README claimed at the
time that the solver "cannot decay unnoticed", and it could.

History. Until 2.2.0 the solver offered three losses and ended in a weighted
multiplicative refit. CIM is now the only loss -- Huber's ``c/|E|`` never
approaches zero and leaves no gap to threshold in, and the column-wise L21
diverges against an elementwise mask -- and the refit is a masked fast-HALS
from a cold start. Both retired losses and the retired refit are reproduced in
experiments/robust_polish so the findings that removed them can be re-run. A
fourth loss, L1, went at 2.0.0 for having no measurable effect; see
attic/removed_in_2_0.py.
"""

import unittest
import warnings

import numpy as np

from enainem import EnAInem
from enainem._polish import _cim_weights, _fit_polished_coordinate_descent
from enainem.core import _fit_coordinate_descent

N_ROWS, N_COLS, RANK = 120, 25, 3


def _clean_matrix(seed=0):
    rng = np.random.default_rng(seed)
    F = [np.maximum(rng.exponential(size=(n, RANK)), 0) for n in (N_ROWS, N_COLS)]
    X = np.einsum("ik,jk->ij", *F)
    return np.maximum(X + 0.02 * X.mean() * rng.random(X.shape), 0)


def _fit(X, robust=False, seed=7, max_iter=200, mask=False):
    rng = np.random.default_rng(seed)
    B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in X.shape]
    args = (X, B0, [True, True], np.zeros(2), np.zeros(2), 1e-6, max_iter, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not robust:
            out = _fit_coordinate_descent(*args)
        else:
            out = _fit_polished_coordinate_descent(      # a matrix: 0.1
                *args, return_mask=mask, target_polish_tau=0.1)
    fitted = np.einsum("ik,jk->ij", *[np.asarray(b) for b in out[0]])
    return (fitted, out[4]) if mask else fitted


def _nrmse(truth, fitted, where):
    return np.sqrt(((truth[where] - fitted[where]) ** 2).mean()) / truth[where].std()


class TestScatteredOutliers(unittest.TestCase):
    """Gross outliers sprinkled over individual entries."""

    @classmethod
    def setUpClass(cls):
        cls.X = _clean_matrix()
        rng = np.random.default_rng(1)
        cls.idx = rng.choice(cls.X.size, 40, replace=False)
        cls.corrupt = cls.X.copy()
        cls.corrupt.flat[cls.idx] = cls.X.max() * 12
        clean = np.ones(cls.X.size, bool)
        clean[cls.idx] = False
        cls.clean = clean.reshape(cls.X.shape)
        cls.bad = ~cls.clean
        cls.plain = _nrmse(cls.X, _fit(cls.corrupt), cls.clean)

    def test_plain_fit_is_wrecked(self):
        self.assertAlmostEqual(self.plain, 5.0664, places=3)

    def test_robust_fit_recovers_the_structure(self):
        got = _nrmse(self.X, _fit(self.corrupt, robust=True), self.clean)
        self.assertAlmostEqual(got, 0.0064, places=3)
        self.assertLess(got, self.plain / 100)

    def test_mask_is_exactly_the_corrupted_entries(self):
        _, keep = _fit(self.corrupt, robust=True, mask=True)
        flagged = ~keep
        self.assertEqual(int((flagged & self.bad).sum()), int(self.bad.sum()))
        self.assertEqual(int((flagged & self.clean).sum()), 0)


class TestColumnOutliers(unittest.TestCase):
    """Whole columns corrupted -- invisible to a residual-ranking scheme, since
    a constant block is rank-1 and the model absorbs it."""

    @classmethod
    def setUpClass(cls):
        cls.X = _clean_matrix()
        cls.bad_cols = [3, 11, 19]
        cls.corrupt = cls.X.copy()
        cls.corrupt[:, cls.bad_cols] = cls.X.max() * 12
        cls.clean = np.ones(cls.X.shape, bool)
        cls.clean[:, cls.bad_cols] = False
        cls.bad = ~cls.clean
        cls.plain = _nrmse(cls.X, _fit(cls.corrupt), cls.clean)

    def test_plain_fit_is_wrecked(self):
        self.assertAlmostEqual(self.plain, 0.8507, places=3)

    def test_robust_fit_recovers_the_structure(self):
        got = _nrmse(self.X, _fit(self.corrupt, robust=True), self.clean)
        self.assertAlmostEqual(got, 0.0063, places=3)
        self.assertLess(got, self.plain / 100)

    def test_mask_is_exactly_the_corrupted_columns(self):
        _, keep = _fit(self.corrupt, robust=True, mask=True)
        flagged = ~keep
        self.assertEqual(int((flagged & self.bad).sum()), int(self.bad.sum()))
        self.assertEqual(int((flagged & self.clean).sum()), 0)


class TestCleanData(unittest.TestCase):
    """What the flag costs when there is nothing to find.

    The scale is ``nanmean(E^2)``, which outliers inflate; with no outliers it
    collapses to the fit residual and the threshold starts condemning honest
    data. At the default ``target_polish_tau`` of 0.1 the cost here is a
    factor of 1.4; at 0.5 the mask trims some 400 of 3,000 entries and costs
    a factor of two.
    """

    @classmethod
    def setUpClass(cls):
        cls.X = _clean_matrix()
        cls.everywhere = np.ones(cls.X.shape, bool)
        cls.plain = _nrmse(cls.X, _fit(cls.X), cls.everywhere)

    def test_cost_on_clean_data_is_modest(self):
        got = _nrmse(self.X, _fit(self.X, robust=True), self.everywhere)
        self.assertAlmostEqual(got, 0.0086, places=3)
        self.assertLess(got, 1.5 * self.plain)

    def test_a_high_threshold_would_trim_far_more(self):
        rng = np.random.default_rng(7)
        B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in self.X.shape]
        args = (self.X, B0, [True, True], np.zeros(2), np.zeros(2), 1e-6, 200, 0, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, _, tight = _fit_polished_coordinate_descent(
                *args, target_polish_tau=1e-2, return_mask=True)
            _, _, _, _, loose = _fit_polished_coordinate_descent(
                *args, target_polish_tau=0.5, return_mask=True)
        self.assertLess(int((~tight).sum()), 250)
        self.assertGreater(int((~loose).sum()), 2 * int((~tight).sum()))


class TestMissingValues(unittest.TestCase):
    """Missing data was refused before 2.2.0.

    The stated reason -- polishing pulls the target toward a mean that has no
    meaning for an unmeasured entry -- is true of the target, and is a reason to
    leave those entries alone rather than to refuse the data. The target now
    keeps NaN where the data does.
    """

    def test_missing_values_are_accepted_and_outliers_still_found(self):
        X = _clean_matrix()
        rng = np.random.default_rng(1)
        idx = rng.choice(X.size, 40, replace=False)
        corrupt = X.copy()
        corrupt.flat[idx] = X.max() * 12
        bad = np.zeros(X.size, bool)
        bad[idx] = True
        bad = bad.reshape(X.shape)
        gone = np.random.default_rng(9).choice(
            np.flatnonzero(~bad.ravel()), 450, replace=False)
        corrupt.ravel()[gone] = np.nan

        fitted, keep = _fit(corrupt, robust=True, mask=True)
        observed = ~np.isnan(corrupt)
        scored = observed & ~bad
        self.assertAlmostEqual(_nrmse(X, fitted, scored), 0.0064, places=3)
        self.assertEqual(int(((~keep) & bad).sum()), int(bad.sum()))
        self.assertTrue(np.isfinite(fitted).all())


class TestWeights(unittest.TestCase):

    def setUp(self):
        self.X = _clean_matrix()
        rng = np.random.default_rng(2)
        self.B = [np.maximum(rng.random((n, RANK)), 1e-3) for n in self.X.shape]

    def test_weights_are_bounded_and_finite(self):
        D = _cim_weights(self.X, self.B)
        self.assertEqual(D.shape, self.X.shape)
        self.assertTrue(np.isfinite(D).all())
        self.assertGreaterEqual(D.min(), 0.0)
        self.assertLessEqual(D.max(), 1.0 + 1e-12)

    def test_weights_ignore_missing_entries(self):
        X = self.X.copy()
        X[0, 0] = np.nan
        D = _cim_weights(X, self.B)
        self.assertTrue(np.isfinite(D).all())


class TestEstimatorAndGuards(unittest.TestCase):

    def test_estimator_exposes_the_rejected_entries(self):
        X = _clean_matrix()
        rng = np.random.default_rng(1)
        idx = rng.choice(X.size, 40, replace=False)
        corrupt = X.copy()
        corrupt.flat[idx] = X.max() * 12
        bad = np.zeros(X.size, bool)
        bad[idx] = True

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = EnAInem(n_components=RANK, max_iter=200, robust=True)
            est.fit_transform(corrupt)
        self.assertTrue(hasattr(est, "outliers_"))
        self.assertEqual(est.outliers_.shape, X.shape)
        self.assertTrue(est.outliers_.ravel()[bad].all())

    def test_ism_warns_and_is_not_robust(self):
        """ISM cannot use the flag, and says so rather than appearing to.

        Polishing ISM's preliminary NMF -- the one fit there that sees a
        matrix -- was tried on 24 Dec 2026 and destroys the model; see the
        comment in _fit_integrate_sources.
        """
        rng = np.random.default_rng(6)
        F = [np.maximum(rng.exponential(size=(n, RANK)), 0) for n in (60, 12, 14)]
        views = [F[0] @ F[1].T, F[0] @ F[2].T]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            robust = EnAInem(n_components=RANK, n_embed=RANK, max_iter=100,
                             random_state=2, robust=True).fit_transform(views)
            said = [w for w in caught if issubclass(w.category, UserWarning)
                    and "not applied to ISM" in str(w.message)]
        self.assertTrue(said, "ISM must say the flag was not applied")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = EnAInem(n_components=RANK, n_embed=RANK, max_iter=100,
                            random_state=2).fit_transform(views)
        self.assertAlmostEqual(robust["relative_error"],
                               plain["relative_error"], places=10)

    def test_tensors_are_fitted_and_checked_on_request(self):
        rng = np.random.default_rng(4)
        F = [rng.exponential(size=(n, RANK)) for n in (40, 15, 8)]
        T = np.einsum("ik,jk,lk->ijl", *F)
        T = np.maximum(T + 0.02 * T.mean() * rng.random(T.shape), 0)
        bad = np.zeros(T.shape, bool)
        bad[:, :, 2] = True                     # one slice corrupted
        Tc = T.copy()
        Tc[bad] = 12 * T.max()
        m = EnAInem(n_components=RANK, robust=True, random_state=0,
                    holdout=True, holdout_cut=0.05)
        out = m.fit_transform(Tc)
        fitted = m.generate_tensor(out["B"])
        nrmse = np.sqrt(((T - fitted)[~bad] ** 2).mean()) / T[~bad].std()
        self.assertLess(nrmse, 0.05)
        self.assertTrue(m.outliers_[bad].all())
        self.assertLess(m.holdout_error_, 0.05)

    def test_a_tensor_fit_failing_its_check_is_refused(self):
        import enainem._polish as polish
        from enainem import UnverifiedFitError
        rng = np.random.default_rng(4)
        T = np.einsum("ik,jk,lk->ijl", *[rng.exponential(size=(n, RANK)) for n in (40, 15, 8)])
        m = EnAInem(n_components=RANK, robust=True, random_state=0,
                    holdout=True, holdout_cut=1e-9)     # nothing can pass
        with self.assertRaises(UnverifiedFitError):
            m.fit_transform(T)
        self.assertEqual(m.outliers_.shape, T.shape)
        self.assertGreaterEqual(m.holdout_error_, 0.0)

    def test_nothing_is_held_out_unless_asked(self):
        rng = np.random.default_rng(4)
        factors = [rng.exponential(size=(n, RANK)) for n in (40, 15, 8)]
        for X in (factors[0] @ factors[1].T, np.einsum("ik,jk,lk->ijl", *factors)):
            m = EnAInem(n_components=RANK, robust=True, random_state=0)
            m.fit_transform(X)
            self.assertIsNone(m.holdout_error_)

    def test_tensors_still_run_on_the_private_path(self):
        rng = np.random.default_rng(4)
        F = [np.maximum(rng.exponential(size=(n, RANK)), 0) for n in (40, 15, 8)]
        T = np.einsum("ik,jk,lk->ijl", *F)
        T = np.maximum(T + 0.02 * T.mean() * rng.random(T.shape), 0)
        B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in T.shape]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, err = _fit_polished_coordinate_descent(
                T, B0, [True] * 3, np.zeros(3), np.zeros(3), 1e-6, 200, 0, 0)
        self.assertLess(err, 0.2)


if __name__ == "__main__":
    unittest.main()
