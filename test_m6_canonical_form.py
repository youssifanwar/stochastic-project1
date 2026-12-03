"""Unit tests for m6_canonical_form.py (standard-library unittest)."""

import unittest
import numpy as np

from m6_canonical_form import (
    make_absorbing, canonical_form, fundamental_matrix, run_canonical_analysis,
)
from m7_absorption_analysis import run_absorption_analysis


class TestCanonicalForm(unittest.TestCase):
    P = np.array([[0.8, 0.15, 0.05], [0.2, 0.6, 0.2], [0.05, 0.15, 0.8]])

    def test_target_row_becomes_absorbing(self):
        Pa = make_absorbing(self.P, 2)
        np.testing.assert_array_equal(Pa[2], [0, 0, 1])
        np.testing.assert_array_equal(Pa[:2], self.P[:2])
        np.testing.assert_allclose(Pa.sum(axis=1), 1.0)

    def test_input_not_modified(self):
        P0 = self.P.copy()
        make_absorbing(self.P, 2)
        np.testing.assert_array_equal(self.P, P0)

    def test_partition_shapes_and_blocks(self):
        Pc, Q, R, order = canonical_form(self.P, 2)
        self.assertEqual(Q.shape, (2, 2))
        self.assertEqual(R.shape, (2, 1))
        np.testing.assert_allclose(Q, self.P[:2, :2])
        np.testing.assert_allclose(R[:, 0], self.P[:2, 2])
        np.testing.assert_allclose(Q.sum(axis=1) + R.sum(axis=1), 1.0)

    def test_reorders_when_target_not_last(self):
        Pc, Q, R, order = canonical_form(self.P, 0)
        self.assertEqual(order, [1, 2, 0])
        np.testing.assert_array_equal(Pc[-1], [0, 0, 1])

    def test_N_known_value(self):
        # Q = [[0.5, 0.25], [0.25, 0.5]]: det(I - Q) = 0.1875 -> N = [[8/3, 4/3], [4/3, 8/3]]
        Q = np.array([[0.5, 0.25], [0.25, 0.5]])
        N = fundamental_matrix(Q)
        np.testing.assert_allclose(N, [[8 / 3, 4 / 3], [4 / 3, 8 / 3]], atol=1e-12)
        np.testing.assert_allclose(N @ (np.eye(2) - Q), np.eye(2), atol=1e-12)

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            fundamental_matrix(np.eye(2))

    def test_project_data_and_m7_handoff(self):
        res = run_canonical_analysis("states.npy")
        self.assertTrue(np.all(res["N"] >= 0))
        self.assertLess(res["series_error"], 1e-8)
        out = run_absorption_analysis(res["N"], res["R"])
        np.testing.assert_allclose(out["B"], 1.0, atol=1e-8)
        self.assertEqual(out["t"].shape, (2,))


if __name__ == "__main__":
    unittest.main()
