"""Unit tests for m4_nstep.py (unittest)."""
import unittest
import numpy as np
from m4_nstep import matrix_power, n_step_distribution, evolution


class TestNStep(unittest.TestCase):
    P = np.array([[0.7, 0.3], [0.4, 0.6]])

    def test_matrix_power_matches_numpy(self):
        P3 = np.array([[.8, .15, .05], [.2, .6, .2], [.05, .15, .8]])
        for n in (0, 1, 2, 3, 7, 50):
            np.testing.assert_allclose(matrix_power(P3, n), np.linalg.matrix_power(P3, n), atol=1e-12)

    def test_two_step_by_hand(self):
        np.testing.assert_allclose(n_step_distribution([1, 0], self.P, 2), [0.61, 0.39])

    def test_converges_to_steady_state(self):
        np.testing.assert_allclose(n_step_distribution([1, 0], self.P, 50), [4 / 7, 3 / 7], atol=1e-10)

    def test_evolution_rows_sum_to_one(self):
        t = evolution(np.array([1.0, 0.0]), self.P, 25)
        self.assertEqual(t.shape, (25, 2))
        np.testing.assert_allclose(t.sum(axis=1), 1.0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            n_step_distribution([0.5, 0.2], self.P, 2)
        with self.assertRaises(ValueError):
            matrix_power(self.P, -1)


if __name__ == "__main__":
    unittest.main()
