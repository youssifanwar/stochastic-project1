# stochastic-project1
-M2 Delivery: Problem Formulation and Markov Property Check

## Files (all new; no existing file is modified)
| File | Purpose |
|---|---|
| `m2_markov_check.py` | Validates `states.npy` against `day.csv`, runs the one-step, previous-state and two-step analyses, prints results, saves figures |
| `test_m2_markov_check.py` | 19 unit tests (standard-library `unittest`) |
| `m2_report.md` | Report section for the final Project 1 report |
| `figures/m2/fig1_one_step_matrix.png` | One-step transition probabilities with counts |
| `figures/m2/fig2_previous_state_dependency.png` | P(next given current) vs P(next given current, previous) |
| `figures/m2/fig3_two_step_comparison.png` | Observed two-day transitions vs P x P |
| `M2_DELIVERY_README.md` | This file |

## How to add to the repository
Unzip `P1_M2_Delivery.zip` into the Project 1 repository root (next to `day.csv`, `states.npy`, `m1_states.py`). It only adds files.

## How to run (from the repository root)
```
python m2_markov_check.py
python -m unittest test_m2_markov_check -v
```
Dependencies: Python 3, NumPy, Pandas, Matplotlib (no others, no pytest needed). Figures are written to `figures/m2/`.

## Reusable functions in `m2_markov_check.py`
- `validate_states(states, n_states=3, expected_length=None)`: checks a state sequence.
- `count_transitions(states)`: 3x3 one-step count matrix.
- `count_lag_transitions(states, lag)`: counts of (X_t, X_{t+lag}); `lag=2` gives two-day counts.
- `count_second_order(states)`: 3x3x3 counts T[k, i, j] of (X_{t-1}, X_t, X_{t+1}).
- `row_normalize(counts)`: normalises over the last axis; zero-count rows become NaN (not 0).
- `total_variation(p, q)`: distance between two distributions.

M3 owns the final transition matrix. M2's matrix is only used for the checks; the counts above are identical in method and can be used to cross-check M3.

## Notes
- `m1_states.py` is a script (it runs and rewrites `states.npy` on import), so it is not imported; M1's thresholds (3740, 5312) are re-declared in M2 and cross-checked against `states.npy`.
- Git may show `day.csv` and `m1_states.py` as modified because of line endings only; M2 did not change them.