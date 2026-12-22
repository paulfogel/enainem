"""Tests for Target Polish (enainem._polish).

The solver is not reachable from ``EnAInem`` and is called directly here. The
point of these tests is less to pin behavior down than to keep the code alive:
Target Polish and the random-completions path both decayed under 1.x precisely
because nothing exercised them.

What is asserted is what has been measured. On a 120 x 25 problem at rank 3:

    corruption scattered over 40 entries, NRMSE on the uncorrupted entries
        CIM 0.0086   Huber 0.5232   L1 5.3534   L21 5.6766   plain 5.3541

    three wholly corrupted columns, NRMSE on the clean columns
        CIM 0.2586   Huber 0.6710   L1 0.8507   L21 0.2841   plain 0.8507

CIM resists both. L21 weights whole columns, so it resists column corruption
and not scattered corruption, which is what it is for. Huber helps partly. L1
tracks the plain solver to four figures in both cases, which is recorded below
as an expected failure rather than asserted away.
"""

import unittest
import warnings

import numpy as np

from enainem._polish import (
    ROBUST_LOSSES,
    fit_polished_coordinate_descent,
    robust_weights,
)
from enainem.core import _fit_coordinate_descent

N_ROWS, N_COLS, RANK = 120, 25, 3


def _clean_matrix(seed=0):
    rng = np.random.default_rng(seed)
    F = [np.maximum(rng.exponential(size=(n, RANK)), 0) for n in (N_ROWS, N_COLS)]
    X = np.einsum("ik,jk->ij", *F)
    return np.maximum(X + 0.02 * X.mean() * rng.random(X.shape), 0)


def _fit(X, loss=None, seed=7, max_iter=200):
    rng = np.random.default_rng(seed)
    B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in X.shape]
    args = (X, B0, [True, True], np.zeros(2), np.zeros(2), 1e-6, max_iter, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if loss is None:
            B = _fit_coordinate_descent(*args)[0]
        else:
            B = fit_polished_coordinate_descent(*args, loss)[0]
    return np.einsum("ik,jk->ij", *[np.asarray(b) for b in B])


def _nrmse(truth, fitted, mask):
    return np.sqrt(((truth[mask] - fitted[mask]) ** 2).mean()) / truth[mask].std()


class TestScatteredOutliers(unittest.TestCase):
    """Gross outliers sprinkled over individual entries."""

    @classmethod
    def setUpClass(cls):
        cls.X = _clean_matrix()
        rng = np.random.default_rng(1)
        cls.idx = rng.choice(cls.X.size, 40, replace=False)
        cls.corrupt = cls.X.copy()
        cls.corrupt.flat[cls.idx] = cls.X.max() * 12
        cls.mask = np.ones(cls.X.size, bool)
        cls.mask[cls.idx] = False
        cls.mask = cls.mask.reshape(cls.X.shape)
        cls.plain = _nrmse(cls.X, _fit(cls.corrupt), cls.mask)

    def test_cim_resists(self):
        got = _nrmse(self.X, _fit(self.corrupt, "CIM"), self.mask)
        self.assertLess(got, 0.05, "CIM should all but ignore scattered outliers")
        self.assertLess(got, self.plain / 10)

    def test_huber_helps(self):
        got = _nrmse(self.X, _fit(self.corrupt, "Huber"), self.mask)
        self.assertLess(got, self.plain / 2, "Huber should at least halve the damage")

    @unittest.expectedFailure
    def test_l1_has_no_effect(self):
        """L1 tracks the unpolished solver to four figures.

        In ``robust_weights`` the L1 weights are ``1 / (|E| + eps**2)`` with
        ``eps = X.var() / n_components``, so ``eps**2`` is of order
        ``(X.var() / k)**2``. Where that dominates the residual the weights are
        near-constant and the polished target is the data. Whether the scaling
        is wrong or the test is unrepresentative has not been established, so
        the gap is recorded rather than asserted away.
        """
        got = _nrmse(self.X, _fit(self.corrupt, "L1"), self.mask)
        self.assertLess(got, self.plain / 2)


class TestColumnOutliers(unittest.TestCase):
    """Whole columns corrupted, which is what a column-wise loss is for."""

    @classmethod
    def setUpClass(cls):
        cls.X = _clean_matrix()
        cls.bad = [3, 11, 19]
        cls.corrupt = cls.X.copy()
        cls.corrupt[:, cls.bad] = cls.X.max() * 12
        cls.mask = np.ones(cls.X.shape, bool)
        cls.mask[:, cls.bad] = False
        cls.plain = _nrmse(cls.X, _fit(cls.corrupt), cls.mask)

    def test_l21_resists_column_corruption(self):
        got = _nrmse(self.X, _fit(self.corrupt, "L21"), self.mask)
        self.assertLess(got, self.plain / 2,
                        "L21 weights whole columns and should handle this case")

    def test_cim_resists_column_corruption_too(self):
        got = _nrmse(self.X, _fit(self.corrupt, "CIM"), self.mask)
        self.assertLess(got, self.plain / 2)


class TestRobustWeights(unittest.TestCase):

    def setUp(self):
        self.X = _clean_matrix()
        rng = np.random.default_rng(2)
        self.B = [np.maximum(rng.random((n, RANK)), 1e-3) for n in self.X.shape]

    def test_weights_are_bounded_and_finite(self):
        for loss in ROBUST_LOSSES:
            with self.subTest(loss=loss):
                D = robust_weights(self.X, self.B, loss=loss)
                self.assertEqual(D.shape, self.X.shape)
                self.assertTrue(np.isfinite(D).all())
                self.assertGreaterEqual(D.min(), 0.0)
                self.assertLessEqual(D.max(), 1.0 + 1e-12)

    def test_unknown_loss_is_refused(self):
        with self.assertRaises(ValueError):
            robust_weights(self.X, self.B, loss="Tukey")

    def test_l21_refuses_a_tensor(self):
        rng = np.random.default_rng(3)
        T = np.maximum(rng.random((10, 8, 6)), 0)
        B = [np.maximum(rng.random((n, RANK)), 1e-3) for n in T.shape]
        with self.assertRaises(ValueError):
            robust_weights(T, B, loss="L21")


class TestTensorAndGuards(unittest.TestCase):

    def test_three_way_tensor_runs(self):
        rng = np.random.default_rng(4)
        F = [np.maximum(rng.exponential(size=(n, RANK)), 0) for n in (40, 15, 8)]
        T = np.einsum("ik,jk,lk->ijl", *F)
        T = np.maximum(T + 0.02 * T.mean() * rng.random(T.shape), 0)
        B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in T.shape]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, err = fit_polished_coordinate_descent(
                T, B0, [True] * 3, np.zeros(3), np.zeros(3), 1e-6, 200, 0, 0, "CIM"
            )
        self.assertLess(err, 0.2)

    def test_missing_values_are_refused(self):
        X = _clean_matrix()
        X[0, 0] = np.nan
        rng = np.random.default_rng(5)
        B0 = [np.maximum(rng.random((n, RANK)), 1e-3) for n in X.shape]
        with self.assertRaises(ValueError):
            fit_polished_coordinate_descent(
                X, B0, [True, True], np.zeros(2), np.zeros(2), 1e-6, 50, 0, 0, "CIM"
            )


if __name__ == "__main__":
    unittest.main()
