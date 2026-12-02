"""Tests for m2_markov_check.py.  Run from repo root:
    python -m unittest test_m2_markov_check -v
"""
import unittest

import numpy as np
import pandas as pd

import m2_markov_check as m2


class TestValidation(unittest.TestCase):
    def test_accepts_valid(self):
        out = m2.validate_states(np.array([0, 1, 2, 1]))
        self.assertEqual(out.tolist(), [0, 1, 2, 1])

    def test_rejects_bad_values_shape_type_length(self):
        with self.assertRaises(ValueError):
            m2.validate_states(np.array([0, 1, 3]))
        with self.assertRaises(ValueError):
            m2.validate_states(np.array([0, 1, -1]))
        with self.assertRaises(ValueError):
            m2.validate_states(np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            m2.validate_states(np.array([0.0, 1.0, 2.0]))
        with self.assertRaises(ValueError):
            m2.validate_states(np.array([0, 1, 2]), expected_length=5)

    def test_threshold_boundaries(self):
        got = m2.discretize_cnt([3740, 3741, 5312, 5313])
        self.assertEqual(got.tolist(), [0, 1, 1, 2])

    def test_alignment_with_day_csv(self):
        df = pd.DataFrame({"dteday": ["2011-01-01", "2011-01-02", "2011-01-03"],
                           "cnt": [100, 4000, 6000]})
        m2.validate_against_day_csv(np.array([0, 1, 2]), df)
        with self.assertRaises(ValueError):
            m2.validate_against_day_csv(np.array([0, 2, 2]), df)
        gap = df.copy()
        gap.loc[2, "dteday"] = "2011-01-05"
        with self.assertRaises(ValueError):
            m2.validate_against_day_csv(np.array([0, 1, 2]), gap)

    def test_real_artifacts_if_present(self):
        try:
            states = np.load("states.npy")
            day = pd.read_csv("day.csv")
        except OSError:
            self.skipTest("run from repository root")
        m2.validate_states(states, expected_length=731)
        m2.validate_against_day_csv(states, day)
        self.assertEqual(np.bincount(states).tolist(), [244, 244, 243])


class TestCounts(unittest.TestCase):
    def test_hand_computed_one_step(self):
        s = np.array([0, 0, 1, 2, 2, 1, 0])
        c = m2.count_transitions(s)
        expected = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        np.testing.assert_array_equal(c, expected)
        self.assertEqual(c.sum(), len(s) - 1)
        self.assertEqual(c.shape, (3, 3))

    def test_probabilities_normalise(self):
        s = np.array([0, 0, 1, 2, 2, 1, 0, 1, 1, 2])
        p = m2.row_normalize(m2.count_transitions(s))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_zero_rows_are_nan_not_zero(self):
        s = np.array([0, 0, 1, 1, 0])  # state 2 never appears
        p = m2.row_normalize(m2.count_transitions(s))
        self.assertTrue(np.isnan(p[2]).all())
        np.testing.assert_allclose(p[:2].sum(axis=1), 1.0)

    def test_second_order_counts(self):
        s = np.array([0, 1, 2, 1, 0, 1, 2])
        t = m2.count_second_order(s)
        self.assertEqual(t.sum(), len(s) - 2)
        self.assertEqual(t[0, 1, 2], 2)   # 0,1,2 occurs twice
        self.assertEqual(t[1, 2, 1], 1)
        self.assertEqual(t[2, 1, 0], 1)
        self.assertEqual(t[1, 0, 1], 1)
        # marginalising the previous state is consistent with (n-2) transitions
        np.testing.assert_array_equal(t.sum(axis=0),
                                      m2.count_transitions(s[1:]))


class TestConditional(unittest.TestCase):
    def test_unobserved_combination_is_nan(self):
        s = np.array([0, 1, 2, 1, 0, 1, 2])
        res = m2.previous_state_analysis(s)
        self.assertEqual(res["n_ki"][2, 2], 0)
        self.assertTrue(np.isnan(res["p_second"][2, 2]).all())
        self.assertTrue(np.isnan(res["tv"][2, 2]))
        observed = res["n_ki"] > 0
        sums = res["p_second"].sum(axis=2)[observed]
        np.testing.assert_allclose(sums, 1.0)

    def test_exact_first_order_pattern_has_zero_tv(self):
        # alternating blocks: after (k,i) the next state is the same for every k
        # that occurs, so TV between P(.|i,k) and P(.|i) is 0 for a constant map
        s = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        res = m2.previous_state_analysis(s)
        self.assertAlmostEqual(res["tv"][0, 1], 0.0)
        self.assertAlmostEqual(res["tv"][1, 0], 0.0)

    def test_detects_second_order_dependence(self):
        # next state equals the previous state: strongly second-order
        s = np.array([0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0])
        res = m2.previous_state_analysis(s)
        self.assertGreater(np.nanmax(res["tv"]), 0.3)

    def test_total_variation(self):
        self.assertAlmostEqual(m2.total_variation([1, 0, 0], [0, 1, 0]), 1.0)
        self.assertAlmostEqual(m2.total_variation([.5, .5, 0], [.5, .5, 0]), 0.0)


class TestTwoStep(unittest.TestCase):
    def test_lag_two_counts(self):
        s = np.array([0, 1, 2, 0, 1])
        c = m2.count_lag_transitions(s, 2)
        expected = np.zeros((3, 3), dtype=int)
        expected[0, 2] = 1   # t=0 -> t=2
        expected[1, 0] = 1   # t=1 -> t=3
        expected[2, 1] = 1   # t=2 -> t=4
        np.testing.assert_array_equal(c, expected)
        self.assertEqual(c.sum(), len(s) - 2)

    def test_lag_one_equals_count_transitions(self):
        s = np.array([0, 1, 1, 2, 0, 2, 2, 1])
        np.testing.assert_array_equal(m2.count_lag_transitions(s, 1),
                                      m2.count_transitions(s))

    def test_invalid_lag(self):
        with self.assertRaises(ValueError):
            m2.count_lag_transitions(np.array([0, 1, 2]), 3)

    def test_prediction_is_matrix_square_and_stochastic(self):
        s = np.array([0, 0, 1, 2, 2, 1, 0, 1, 1, 2, 0, 0])
        counts2, p_obs, p_pred, diff = m2.two_step_analysis(s)
        p = m2.row_normalize(m2.count_transitions(s))
        np.testing.assert_allclose(p_pred, p @ p)
        np.testing.assert_allclose(p_pred.sum(axis=1), 1.0)
        np.testing.assert_allclose(p_obs.sum(axis=1), 1.0)
        np.testing.assert_allclose(diff, p_obs - p_pred)
        self.assertEqual(p_pred.shape, (3, 3))

    def test_two_step_undefined_when_state_missing(self):
        with self.assertRaises(ValueError):
            m2.two_step_analysis(np.array([0, 1, 0, 1, 0, 1]))

    def test_simulated_chain_is_valid(self):
        p = np.array([[.9, .1, 0], [.1, .8, .1], [0, .2, .8]])
        x = m2.simulate_chain(p, 500, np.random.default_rng(0), 0)
        m2.validate_states(x)
        self.assertEqual(x.size, 500)


if __name__ == "__main__":
    unittest.main()
