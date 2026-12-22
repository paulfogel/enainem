"""Tests for the ISM paths that take a user-supplied initialization.

These exercise fit_transform(X, B=...) and the H_mask argument. Both were
unreachable before: the shape checks on each raised before the fit started, so
no existing test could have caught what the fits then did.
"""

import unittest
import warnings

import numpy as np

from enainem import EnAInem

N_ROWS = 200
K = 3
SEED = 20261221


def make_views(n_views=2, seed=SEED):
    """Two or three nonnegative views sharing the row mode, from a known factorization."""
    rng = np.random.default_rng(seed)
    B = rng.random((N_ROWS, K)) * (rng.random((N_ROWS, K)) < 0.3)
    widths = (20, 25, 18)[:n_views]
    views = []
    for n in widths:
        H = rng.random((n, K)) * (rng.random((n, K)) < 0.4)
        views.append(np.maximum(B @ H.T + 0.01 * rng.random((N_ROWS, n)), 0))
    return views


def fit(views, B=None, **kwargs):
    model = EnAInem(
        n_components=K,
        init="custom" if B is not None else "nndsvd",
        tol=1e-6,
        verbose=False,
        n_embed=K,
        random_state=2,
        **kwargs,
    )
    views = [v.copy() for v in views]
    if B is None:
        return model.fit_transform(views)
    return model.fit_transform(views, B=B, update=kwargs.pop("update", True))


DATASET_SEEDS = (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)


def supplied_b_ratios(n_views):
    """Error with the optimum supplied as B, over the error without, per dataset."""
    ratios = []
    for seed in DATASET_SEEDS:
        views = make_views(n_views, seed)
        ref = fit(views)
        out = fit(views, B=np.asarray(ref["B"][0]).copy())
        ratios.append(round(out["relative_error"] / ref["relative_error"], 3))
    return ratios


class TestSuppliedB(unittest.TestCase):
    """fit_transform(X, B=..., init='custom') on the ISM path."""

    def setUp(self):
        warnings.filterwarnings("ignore", message="Maximum number of iterations")
        self.X = make_views()
        self.ref = fit(self.X)
        self.B_ref = np.asarray(self.ref["B"][0])

    def test_accepts_a_metascore_matrix(self):
        """B is validated against the shared row mode, not against the list of views."""
        out = fit(self.X, B=self.B_ref.copy())
        self.assertEqual(np.asarray(out["B"][0]).shape, (N_ROWS, K))

    def test_starting_from_the_optimum_stays_there(self):
        """The reference solution fed back in must not degrade.

        Regression test for the uninitialized view-mapping: before the fix,
        concat.H was left at all ones when B was supplied, and the fit came
        back with a relative error several times the one it went in with.

        Measured over several datasets rather than one, and on the median
        rather than every case, because the two faults have different shapes.
        The bug was systematic -- it degraded every dataset by roughly 3.5x.
        A workflow this non-convex will occasionally settle in a different
        basin on one dataset, and which basin it finds depends on arithmetic
        ordering, so it can differ between platforms for the same input. A
        median over datasets separates the two: a systematic regression moves
        it, a single basin flip does not.
        """
        ratios = supplied_b_ratios(n_views=2)
        self.assertLessEqual(float(np.median(ratios)), 1.05,
                             msg=f"ratios across datasets: {ratios}")

    def test_random_starts_reach_a_comparable_optimum(self):
        """Multi-start is the point of supplying B, so a random start must converge."""
        rng = np.random.default_rng(1)
        errors = []
        for _ in range(3):
            B = rng.random((N_ROWS, K))
            B /= np.linalg.norm(B, ord=1, axis=0)
            errors.append(fit(self.X, B=B)["relative_error"])
        self.assertLess(min(errors), self.ref["relative_error"] * 1.5)

    def test_three_views(self):
        """The same property with three views, read the same way."""
        ratios = supplied_b_ratios(n_views=3)
        self.assertLessEqual(float(np.median(ratios)), 1.05,
                             msg=f"ratios across datasets: {ratios}")

    def test_wrong_shape_is_rejected(self):
        for bad in (np.ones((N_ROWS + 1, K)), np.ones((N_ROWS, K + 1))):
            with self.assertRaises(ValueError):
                fit(self.X, B=bad)

    def test_ignored_when_init_is_not_custom(self):
        model = EnAInem(n_components=K, init="nndsvd", tol=1e-6, verbose=False,
                        n_embed=K, random_state=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = model.fit_transform([v.copy() for v in self.X], B=self.B_ref.copy())
        self.assertTrue(any("ignored" in str(c.message) for c in caught))
        self.assertAlmostEqual(out["relative_error"], self.ref["relative_error"], places=10)

    def test_internal_path_is_unaffected(self):
        """Fitting without B must give exactly what it gave before."""
        again = fit(self.X)
        self.assertAlmostEqual(again["relative_error"], self.ref["relative_error"], places=12)


class TestMemoryOrder(unittest.TestCase):
    """A supplied B must give the same fit whatever its memory layout.

    Callers that work in column-major arrays - R through reticulate, Julia,
    MATLAB - hand over Fortran-ordered arrays. Before the fix these were
    accepted without complaint and fitted several times worse.
    """

    def setUp(self):
        warnings.filterwarnings("ignore", message="Maximum number of iterations")
        self.X = make_views()
        self.ref = fit(self.X)
        self.B_ref = np.asarray(self.ref["B"][0])

    def test_fortran_ordered_b_matches_c_ordered(self):
        c_err = fit(self.X, B=np.ascontiguousarray(self.B_ref))["relative_error"]
        f_err = fit(self.X, B=np.asfortranarray(self.B_ref))["relative_error"]
        self.assertAlmostEqual(c_err, f_err, places=6)

    def test_fortran_ordered_views_are_harmless(self):
        out = fit([np.asfortranarray(v) for v in self.X])
        self.assertAlmostEqual(out["relative_error"],
                               self.ref["relative_error"], places=6)


class TestHMask(unittest.TestCase):
    """The H_mask argument, which masks the concatenated view-mapping."""

    def setUp(self):
        warnings.filterwarnings("ignore", message="Maximum number of iterations")
        self.X = make_views()

    def test_mask_is_applied(self):
        """A mask row set to zero must leave that site unloaded in the result."""
        mask = [np.ones((v.shape[1], K)) for v in self.X]
        mask[0][:5, 0] = 0
        out = fit(self.X, H_mask=mask)
        self.assertTrue((np.asarray(out["B"][1][0])[:5, 0] == 0).all())

    def test_mask_is_shaped_on_the_column_mode(self):
        """A mask shaped on the row mode is the wrong shape and must be rejected."""
        mask = [np.ones((v.shape[0], K)) for v in self.X]
        with self.assertRaises(ValueError):
            fit(self.X, H_mask=mask)

    def test_mask_survives_the_straightening_loop(self):
        """The mask must hold at the end, not only at initialization.

        Each straightening step mixes the loading columns, which does not
        preserve zeros, so a mask applied once at the start used to survive
        or not depending on the problem.
        """
        for n_sites in (6, 10, 20):
            rng = np.random.default_rng(3)
            B = rng.exponential(size=(N_ROWS, K))
            X = [np.maximum(B @ rng.exponential(size=(K, n_sites))
                            + 0.1 * rng.random((N_ROWS, n_sites)), 0)
                 for _ in range(2)]
            mask = [np.ones((n_sites, K)), np.ones((n_sites, K))]
            mask[0][:2, 0] = 0
            out = fit(X, H_mask=mask)
            with self.subTest(n_sites=n_sites):
                self.assertTrue((np.asarray(out["B"][1][0])[:2, 0] == 0).all())

    def test_wrong_number_of_masks_is_rejected(self):
        mask = [np.ones((self.X[0].shape[1], K))]
        with self.assertRaises(ValueError):
            fit(self.X, H_mask=mask)


if __name__ == "__main__":
    unittest.main()
