# stochastic-project1

-M2 Delivery: Problem Formulation and Markov Property Check

## Files (all new; no existing file is modified)

| File                                              | Purpose                                                                                                                              |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `m2_markov_check.py`                            | Validates `states.npy` against `day.csv`, runs the one-step, previous-state and two-step analyses, prints results, saves figures |
| `test_m2_markov_check.py`                       | 19 unit tests (standard-library `unittest`)                                                                                        |
| `m2_report.md`                                  | Report section for the final Project 1 report                                                                                        |
| `figures/m2/fig1_one_step_matrix.png`           | One-step transition probabilities with counts                                                                                        |
| `figures/m2/fig2_previous_state_dependency.png` | P(next given current) vs P(next given current, previous)                                                                             |
| `figures/m2/fig3_two_step_comparison.png`       | Observed two-day transitions vs P x P                                                                                                |
| `M2_DELIVERY_README.md`                         | This file                                                                                                                            |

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



# M4: n-Step Behavior, $\pi_0 P^n$ (R3)

**Module:** `m4_nstep.py` | **Tests:** `test_m4_nstep.py` (5/5 passed) | **Figure:** `figures/m4/fig1_nstep_evolution.png`

## 1. Method

Using the same 3-state daily demand matrix $P$ as M5 (built from `states.npy` with M2's `count_transitions` and `row_normalize`):

- `matrix_power(P, n)` computes $P^n$ from scratch by repeated squaring (checked against `np.linalg.matrix_power`).
- The initial distribution is $\pi_0 = [1, 0, 0]$ (day 0 is Low demand).
- The distribution after $n$ days is $\pi_0 P^n$. `evolution(pi0, P, 25)` builds $n = 1..25$ step by step for the plot.

## 2. Results

| n  | $\pi_0 P^n$ = [Low, Medium, High] |
| -- | ----------------------------------- |
| 2  | [0.6756, 0.2621, 0.0623]            |
| 3  | [0.5896, 0.3028, 0.1076]            |
| 50 | [0.3329, 0.3342, 0.3329]            |

Selected n-step probabilities: $P^2_{Low,Low} = 0.6756$, $P^2_{Low,High} = 0.0623$, $P^3_{Low,High} = 0.1076$, $P^2_{Med,Med} = 0.4936$, $P^3_{Med,Med} = 0.4123$.

## 3. Interpretation

Demand levels persist for a few days. Starting from Low, the chance of still being Low falls from 0.80 after one step to 0.68, then 0.59. Jumping from Low to High is unlikely at first (0.02, 0.06, 0.11) and grows as the chain mixes. By $n = 50$ every row of $P^{50}$ is the same and equals the M5 steady state (about one third each), so the chain forgets its starting state. The largest gap to that limit is 0.15 at $n = 5$, 0.046 at $n = 10$ and 0.0013 at $n = 25$.

![n-step evolution](figures/m4/fig1_nstep_evolution.png)

## 4. How to run (from the repository root)

```
python m4_nstep.py
python -m unittest test_m4_nstep
```

Needs `states.npy` (run `m1_states.py` first if it is missing) and imports `m5_steady_state.py` and `m2_markov_check.py`.

# M5: Steady-State Distribution Analysis (R4)

**Module:** `m5_steady_state.py` | **Tests:** `test_m5_steady_state.py` (4/4 passed) | **Figure:** `figures/m5/fig1_steady_state.png`

## 1. Method

Using the 3-state daily demand transition matrix $P$ estimated from `day.csv` (`states.npy`):

$$
P = \begin{bmatrix}
0.802469 & 0.176955 & 0.020576 \\
0.176230 & 0.659836 & 0.163934 \\
0.020576 & 0.164609 & 0.814815
\end{bmatrix}
$$

Because every entry of $P$ is strictly positive, the Markov chain is irreducible and aperiodic (regular), guaranteeing a unique steady-state distribution $\pi = [\pi_0, \pi_1, \pi_2]$ satisfying $\pi P = \pi$ and $\sum_i \pi_i = 1$.

To solve for $\pi$ exactly, we form the linear system $(P^T - I)\pi = 0$, replace the final equation with the normalization constraint $\pi_0 + \pi_1 + \pi_2 = 1$, and solve $A\pi = b$ via `np.linalg.solve(A, b)`.

## 2. Exact Steady-State Distribution & Verification

| Demand State | Daily Rental Range (`cnt`) | Steady-State ($\pi_i$) | Long-Run Share | Empirical Share (`day.csv`) |
| ------------ | ---------------------------- | ------------------------ | -------------- | ----------------------------- |
| 0 — Low     | $\le 3,740$                | 0.332877                 | 33.29%         | 33.38%                        |
| 1 — Medium  | $3,741\text{–}5,312$      | 0.334247                 | 33.42%         | 33.38%                        |
| 2 — High    | $> 5,312$                  | 0.332877                 | 33.29%         | 33.24%                        |

**Verification checks:**

- **Normalization ($\sum \pi_i = 1$):** Passed (`1.000000000000`).
- **Invariance ($\pi P = \pi$):** Passed (maximum absolute error $5.55 \times 10^{-17}$, machine precision).
- **Convergence ($P^{100}$):** Every row of $P^{100}$ converges to `[0.332877, 0.334247, 0.332877]`, matching $\pi$ within a maximum absolute difference of $2.47 \times 10^{-11}$.

## 3. Interpretation

In the long run—regardless of whether the system starts on a Low, Medium, or High rental day—Capital Bikeshare spends approximately **33.29%** of days in Low demand, **33.42%** in Medium demand, and **33.29%** in High demand.

Two features of the data explain this result:

1. **Quantile-based discretization:** Because the 3 states were partitioned at the 33% and 67% quantiles of `cnt`, the empirical frequencies are nearly uniform (~1/3 each), and the steady-state distribution closely reproduces them (within 0.1 percentage points).
2. **Persistence vs. long-run balance:** Although demand is sticky from one day to the next (80.25% probability of staying Low, 65.98% Medium, and 81.48% High), the off-diagonal transitions between adjacent states are nearly symmetric ($P_{01} \approx P_{10} \approx 0.177$ and $P_{12} \approx P_{21} \approx 0.164$), keeping long-run occupancy balanced across all three regimes.

![Steady-State Distribution](figures/m5/fig1_steady_state.png)
