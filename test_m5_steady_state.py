"""Unit tests for m5_steady_state.py (standard-library unittest)."""

import unittest
import numpy as np

from m5_steady_state import (
    compute_steady_state,
    load_transition_matrix,
    verify_steady_state,
)


class TestSteadyState(unittest.TestCase):
    def test_known_two_state_chain(self):
        # P = [[0.7, 0.3], [0.4, 0.6]] -> exact pi = [4/7, 3/7]
        P = np.array([[0.7, 0.3], [0.4, 0.6]])
        pi = compute_steady_state(P)
        expected = np.array([4.0 / 7.0, 3.0 / 7.0])
        np.testing.assert_allclose(pi, expected, atol=1e-10)
        self.assertTrue(verify_steady_state(P, pi, power=100)["all_passed"])

    def test_symmetric_three_state_chain(self):
        P = np.array([
            [0.5, 0.25, 0.25],
            [0.25, 0.5, 0.25],
            [0.25, 0.25, 0.5],
        ])
        pi = compute_steady_state(P)
        np.testing.assert_allclose(pi, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-10)

    def test_project1_dataset_steady_state(self):
        _, P = load_transition_matrix("states.npy")
        pi = compute_steady_state(P)
        self.assertEqual(pi.shape, (3,))
        self.assertTrue(np.all(pi > 0))
        checks = verify_steady_state(P, pi, power=100)
        self.assertTrue(checks["all_passed"])

    def test_invalid_transition_matrix_raises(self):
        with self.assertRaises(ValueError):
            compute_steady_state(np.array([[0.5, 0.5, 0.0], [0.2, 0.8, 0.0]]))  # non-square
        with self.assertRaises(ValueError):
            compute_steady_state(np.array([[0.5, 0.3], [0.4, 0.6]]))  # row != 1
        with self.assertRaises(ValueError):
            compute_steady_state(np.array([[1.2, -0.2], [0.4, 0.6]]))  # negative entry


if __name__ == "__main__":
    unittest.main()