# Project 1: Markov Chain Model of Daily Bike-Sharing Demand

Discrete-time 3-state Markov chain model of daily Capital Bikeshare rentals (`day.csv`, 731 days from 2011-01-01 to 2012-12-31), implemented from scratch in Python.

## Structure
- `m1_states.py`: Load `day.csv` and discretize `cnt` into `Low` (`<= 3,740`), `Medium` (`3,741-5,312`), and `High` (`> 5,312`).
- `m2_markov_check.py`: First-order Markov property diagnostics (previous-state conditioning and two-step comparison against 2,000 simulated trajectories).
- `m3_transition_matrix.py`: Empirical transition matrix $P$ and state-transition diagram.
- `m4_nstep.py`: $n$-step distributions $\pi_0 P^n$ and matrix powers $P^n$ ($n = 2, 3, 50$).
- `m5_steady_state.py`: Exact stationary distribution $\pi$ and verification against $P^{100}$.
- `m6_canonical_form.py`, `m7_absorption_analysis.py`: Canonical form $P_{\text{canon}}$ (High absorbing), fundamental matrix $N = (I - Q)^{-1}$, absorption probabilities $B = NR$, and expected steps $t = N\mathbf{1}$.
- `m8_subgroup_comparison.py`: Workday vs. non-working day subgroup chains and conditional steady states.
- `Project 1.ipynb`: Executive notebook running the full pipeline.
- `Project1_Report.pdf`: Written project report.

## Quick Run
```bash
python3 -m unittest discover -s . -p "test_m*.py"
```
