"""Tests for P1-M3. Run with python -B -m unittest -v test_m3_transition_matrix."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib
import numpy as np
import pandas as pd

from m2_markov_check import count_transitions, row_normalize, validate_against_day_csv
from m3_transition_matrix import build_transition_matrix, plot_state_diagram

matplotlib.use("Agg")


class TestTransitionMatrix(unittest.TestCase):
    def test_manual_counts_and_orientation(self):
        states = [0, 0, 1, 2, 1, 0, 2]
        counts, _ = build_transition_matrix(states)
        np.testing.assert_array_equal(counts, [[1, 1, 1], [1, 0, 1], [0, 1, 0]])
        self.assertEqual(counts[0, 2], 1)  # Low -> High occurs, High -> Low does not.
        self.assertEqual(counts[2, 0], 0)
        self.assertEqual(counts.sum(), len(states) - 1)

    def test_manual_probabilities_and_row_sums(self):
        counts, P = build_transition_matrix([0, 0, 1, 2, 1, 0, 2])
        self.assertEqual(counts.shape, (3, 3))
        self.assertEqual(P.shape, (3, 3))
        self.assertEqual(counts.dtype, np.int64)
        self.assertEqual(P.dtype, np.float64)
        np.testing.assert_allclose(P, [[1/3, 1/3, 1/3], [1/2, 0, 1/2], [0, 1, 0]])
        np.testing.assert_allclose(P.sum(axis=1), [1.0, 1.0, 1.0])
        self.assertTrue(np.isfinite(P).all() and ((0 <= P) & (P <= 1)).all())

    def test_self_transitions_and_valid_zero_probabilities(self):
        counts, P = build_transition_matrix([0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(np.diag(counts), [1, 1, 1])
        np.testing.assert_array_equal(P, [[0.5, 0.5, 0], [0, 0.5, 0.5], [0, 0, 1]])

    def test_invalid_state_values(self):
        for states in ([0, 1, 2, -1], [0, 1, 2, 3]):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, "outside"):
                build_transition_matrix(states)

    def test_invalid_state_dimensions(self):
        for states in (0, [[0, 1], [2, 0]]):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, "1-D"):
                build_transition_matrix(states)

    def test_non_integer_states(self):
        for states in ([0.0, 1.0, 2.0, 0.0], ["0", "1", "2", "0"], [True] * 4):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, "integer"):
                build_transition_matrix(states)

    def test_empty_or_insufficient_states(self):
        for states in ([], [0], [0, 1]):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, "at least"):
                build_transition_matrix(states)

    def test_state_with_no_outgoing_transitions(self):
        # High is missing in the first case and appears only at the end in the second.
        for states in ([0, 1, 0, 1], [0, 1, 0, 2]):
            with self.subTest(states=states):
                with self.assertRaisesRegex(ValueError, r"outgoing transitions for High \(2\)"):
                    build_transition_matrix(states)

    def test_input_is_unchanged(self):
        states = np.array([0, 1, 2, 0])
        states.setflags(write=False)
        build_transition_matrix(states)
        np.testing.assert_array_equal(states, [0, 1, 2, 0])


class TestProjectData(unittest.TestCase):
    def setUp(self):
        self.here = Path(__file__).resolve().parent
        self.states = np.load(self.here / "states.npy", allow_pickle=False)

    def test_real_sequence_and_reference_matrices(self):
        self.assertEqual(self.states.shape, (731,))
        self.assertEqual(self.states.dtype, np.int64)
        validate_against_day_csv(self.states, pd.read_csv(self.here / "day.csv"))
        np.testing.assert_array_equal(np.bincount(self.states), [244, 244, 243])
        self.assertEqual(self.states[-1], 0)

        counts, P = build_transition_matrix(self.states)
        np.testing.assert_array_equal(counts, [[195, 43, 5], [43, 161, 40], [5, 40, 198]])
        np.testing.assert_array_equal(counts.sum(axis=1), [243, 244, 243])
        self.assertEqual(counts.sum(), 730)
        expected = [[195/243, 43/243, 5/243],
                    [43/244, 161/244, 40/244],
                    [5/243, 40/243, 198/243]]
        np.testing.assert_allclose(P, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(P.sum(axis=1), [1.0, 1.0, 1.0], rtol=0, atol=1e-15)

    def test_agrees_exactly_with_m2(self):
        counts, P = build_transition_matrix(self.states)
        m2_counts = count_transitions(self.states)
        np.testing.assert_array_equal(counts, m2_counts)
        np.testing.assert_array_equal(P, row_normalize(m2_counts))

    def test_agrees_exactly_with_m5(self):
        from m5_steady_state import load_transition_matrix

        _, P = build_transition_matrix(self.states)
        m5_states, m5_P = load_transition_matrix(self.here / "states.npy")
        np.testing.assert_array_equal(m5_states, self.states)
        np.testing.assert_array_equal(P, m5_P)


class TestStateDiagram(unittest.TestCase):
    def test_saves_png_and_closes_figure(self):
        import matplotlib.pyplot as plt

        # A stochastic matrix with a loop and arrows leaving each state.
        P = [[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]
        open_figures = plt.get_fignums()
        with TemporaryDirectory() as directory:
            out_path = Path(directory) / "figures" / "diagram.png"
            self.assertEqual(plot_state_diagram(P, out_path), str(out_path))
            with out_path.open("rb") as image:
                self.assertEqual(image.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertGreater(out_path.stat().st_size, 8)
        self.assertEqual(plt.get_fignums(), open_figures)

    def test_rejects_invalid_probabilities_before_writing(self):
        with TemporaryDirectory() as directory:
            out_path = Path(directory) / "diagram.png"
            for P in (np.eye(2), np.eye(3) * 0.5, np.eye(3) * np.nan,
                      [[1.1, -0.1, 0], [0, 1, 0], [0, 0, 1]]):
                with self.subTest(P=P), self.assertRaises(ValueError):
                    plot_state_diagram(P, out_path)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
