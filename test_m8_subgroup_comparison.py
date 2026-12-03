"""Tests for P1-M8. Run with python -B -m unittest -v test_m8_subgroup_comparison."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from m2_markov_check import validate_against_day_csv
from m3_transition_matrix import build_transition_matrix
from m5_steady_state import compute_steady_state, verify_steady_state
from m8_subgroup_comparison import split_counts, counts_to_P
import m8_subgroup_comparison
print(m8_subgroup_comparison.__file__)


class TestSplitCounts(unittest.TestCase):
    def test_manual_split_by_current_day_type(self):
        states = [0, 1, 2, 0, 1]
        workingday = [1, 1, 0, 0, 1]
        work, wknd = split_counts(states, workingday)
        # 0->1 and 1->2 start on working days; 2->0 and 0->1 start on non-working days.
        np.testing.assert_array_equal(work, [[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        np.testing.assert_array_equal(wknd, [[0, 1, 0], [0, 0, 0], [1, 0, 0]])

    def test_split_adds_up_to_all_transitions(self):
        states = [0, 0, 1, 2, 1, 0, 2]
        workingday = [1, 0, 1, 1, 0, 0, 1]
        work, wknd = split_counts(states, workingday)
        self.assertEqual(work.sum() + wknd.sum(), len(states) - 1)
        self.assertEqual(work.shape, (3, 3))
        self.assertEqual(wknd.shape, (3, 3))


class TestCountsToP(unittest.TestCase):
    def test_rows_sum_to_one(self):
        P = counts_to_P(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]]), "test")
        np.testing.assert_allclose(P, [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
        np.testing.assert_allclose(P.sum(axis=1), [1.0, 1.0, 1.0])

    def test_rejects_state_with_no_outgoing_transitions(self):
        counts = np.array([[5, 3, 2], [0, 0, 0], [1, 1, 1]])
        with self.assertRaisesRegex(ValueError, "no outgoing transitions"):
            counts_to_P(counts, "empty")

    def test_known_steady_state(self):
        # A doubly stochastic matrix has the uniform steady state.
        P = counts_to_P(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]]), "test")
        np.testing.assert_allclose(compute_steady_state(P), [1/3, 1/3, 1/3])


class TestProjectData(unittest.TestCase):
    def setUp(self):
        self.here = Path(__file__).resolve().parent
        self.df = pd.read_csv(self.here / "day.csv").sort_values("instant").reset_index(drop=True)
        self.states = np.load(self.here / "states.npy", allow_pickle=False)

    def test_inputs_aligned(self):
        self.assertEqual(len(self.df), len(self.states))
        validate_against_day_csv(self.states, self.df)
        self.assertTrue((np.diff(self.df["instant"].values) == 1).all())

    def test_split_adds_up_exactly_to_m3(self):
        counts_all, _ = build_transition_matrix(self.states)
        work, wknd = split_counts(self.states, self.df["workingday"].values)
        np.testing.assert_array_equal(work + wknd, counts_all)
        self.assertEqual(work.sum() + wknd.sum(), 730)

    def test_subgroup_matrices_and_steady_states(self):
        work, wknd = split_counts(self.states, self.df["workingday"].values)
        for name, counts in (("Workday", work), ("Weekend", wknd)):
            with self.subTest(group=name):
                P = counts_to_P(counts, name)
                np.testing.assert_allclose(P.sum(axis=1), [1.0, 1.0, 1.0])
                self.assertTrue(((0 <= P) & (P <= 1)).all())

                pi = compute_steady_state(P)
                self.assertAlmostEqual(pi.sum(), 1.0)
                self.assertTrue((pi >= 0).all())
                np.testing.assert_allclose(pi @ P, pi, atol=1e-10)
                self.assertTrue(verify_steady_state(P, pi, power=100)["all_passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)