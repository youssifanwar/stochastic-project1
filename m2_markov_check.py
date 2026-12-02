"""P1-M2: empirical check of the first-order Markov property (R1).

Run from the repository root:   python m2_markov_check.py

Inputs (read-only): states.npy (from m1_states.py) and day.csv.
Outputs: printed results and figures/m2/*.png.

Reusable by other members: count_transitions, row_normalize (M3 owns the
final transition matrix P; the P computed here is for M2's checks only).

NOTE: m1_states.py is a script (it runs and re-saves states.npy on import),
so it is NOT imported here. M1's thresholds are re-declared below and used
only to cross-check states.npy against day.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

# ---- M1 configuration (must match m1_states.py; do not change) ----
LOW_LIMIT = 3740     # state 0: cnt <= 3740
HIGH_LIMIT = 5312    # state 1: 3740 < cnt <= 5312; state 2: cnt > 5312
N_STATES = 3
STATE_NAMES = ["Low", "Medium", "High"]
EXPECTED_LENGTH = 731
EXPECTED_COUNTS = (244, 244, 243)
STATES_PATH = "states.npy"
DAY_PATH = "day.csv"
FIG_DIR = os.path.join("figures", "m2")


# ---------------------------------------------------------------- validation
def discretize_cnt(cnt):
    """Apply M1's thresholds to a vector of daily counts (cross-check only)."""
    cnt = np.asarray(cnt)
    return np.where(cnt <= LOW_LIMIT, 0, np.where(cnt <= HIGH_LIMIT, 1, 2))


def validate_states(states, n_states=N_STATES, expected_length=None):
    """Check that `states` is a 1-D integer sequence with values in {0..n-1}.

    Returns the sequence as an int array; raises ValueError otherwise.
    """
    states = np.asarray(states)
    if states.ndim != 1 or states.size < 3:
        raise ValueError("states must be a 1-D sequence with at least 3 entries")
    if not np.issubdtype(states.dtype, np.integer):
        raise ValueError(f"states must be integer-valued, got {states.dtype}")
    if expected_length is not None and states.size != expected_length:
        raise ValueError(f"expected {expected_length} states, found {states.size}")
    bad = np.setdiff1d(np.unique(states), np.arange(n_states))
    if bad.size:
        raise ValueError(f"states outside {{0..{n_states - 1}}}: {bad.tolist()}")
    return states.astype(int)


def validate_against_day_csv(states, day_df):
    """Verify alignment of states.npy with day.csv (chronology, thresholds)."""
    if len(day_df) != len(states):
        raise ValueError("day.csv and states.npy have different lengths")
    dates = pd.to_datetime(day_df["dteday"])
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("day.csv is not strictly chronological")
    if not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("day.csv has gaps: steps are not exactly one day")
    if day_df["cnt"].isnull().any():
        raise ValueError("missing values in cnt")
    if not np.array_equal(discretize_cnt(day_df["cnt"].to_numpy()), states):
        raise ValueError("states.npy does not match M1 thresholds applied to day.csv")


# ------------------------------------------------------------- counting core
def count_transitions(states, n_states=N_STATES):
    """C[i, j] = #{t : X_t = i, X_{t+1} = j}  (n-1 transitions in total)."""
    states = validate_states(states, n_states)
    counts = np.zeros((n_states, n_states), dtype=int)
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts


def count_lag_transitions(states, lag, n_states=N_STATES):
    """Counts of (X_t = i, X_{t+lag} = j), using the original sequence."""
    states = validate_states(states, n_states)
    if lag < 1 or lag >= states.size:
        raise ValueError("lag must satisfy 1 <= lag < len(states)")
    counts = np.zeros((n_states, n_states), dtype=int)
    np.add.at(counts, (states[:-lag], states[lag:]), 1)
    return counts


def count_second_order(states, n_states=N_STATES):
    """T[k, i, j] = #{t : X_{t-1}=k, X_t=i, X_{t+1}=j}  (n-2 triples)."""
    states = validate_states(states, n_states)
    counts = np.zeros((n_states, n_states, n_states), dtype=int)
    np.add.at(counts, (states[:-2], states[1:-1], states[2:]), 1)
    return counts


def row_normalize(counts):
    """Divide counts by their sum over the LAST axis.

    Rows (or (k, i) combinations) with zero total are returned as NaN, i.e.
    "undefined / not observed" -- never as probability 0 and never as 0/0.
    """
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=-1, keepdims=True)
    probs = np.full(counts.shape, np.nan)
    np.divide(counts, totals, out=probs, where=totals > 0)
    return probs


def total_variation(p, q):
    """0.5 * L1 distance between two distributions (0 = same, 1 = disjoint)."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


# ------------------------------------------------------------------ analyses
def one_step_analysis(states):
    """Check 1: counts and probabilities of one-day transitions."""
    counts = count_transitions(states)
    return counts, row_normalize(counts)


def previous_state_analysis(states):
    """Check 2: P(X_{t+1}=j | X_t=i) versus P(X_{t+1}=j | X_t=i, X_{t-1}=k).

    The first-order probabilities are computed from the SAME n-2 triples
    (rather than the n-1 transitions) so both sides use identical data.
    Returns a dict with counts T[k,i,j], conditional probabilities
    P2nd[k,i,j] (NaN where the (k,i) combination was never observed),
    first-order probabilities P1st[i,j], group sizes n[k,i] and
    total-variation distances tv[k,i] (NaN where undefined).
    """
    triples = count_second_order(states)
    p_first = row_normalize(triples.sum(axis=0))
    p_second = row_normalize(triples)
    n_ki = triples.sum(axis=2)
    tv = np.full((N_STATES, N_STATES), np.nan)
    for k in range(N_STATES):
        for i in range(N_STATES):
            if n_ki[k, i] > 0:
                tv[k, i] = total_variation(p_second[k, i], p_first[i])
    return {"triples": triples, "p_first": p_first, "p_second": p_second,
            "n_ki": n_ki, "tv": tv}


def weighted_mean_tv(n_ki, tv):
    """Average TV distance over observed (k, i) groups, weighted by size."""
    mask = n_ki > 0
    return float((n_ki[mask] * tv[mask]).sum() / n_ki[mask].sum())


def two_step_analysis(states):
    """Observed two-day transitions versus the first-order prediction P x P."""
    p_one = row_normalize(count_transitions(states))
    if np.isnan(p_one).any():
        raise ValueError("a state has no outgoing transition; P x P undefined")
    counts2 = count_lag_transitions(states, 2)
    p_obs = row_normalize(counts2)
    p_pred = p_one @ p_one
    return counts2, p_obs, p_pred, p_obs - p_pred


def simulate_chain(p, n, rng, start):
    """Simulate a first-order chain with matrix p (benchmark only)."""
    cum = np.cumsum(p, axis=1)
    x = np.empty(n, dtype=int)
    x[0] = start
    u = rng.random(n)
    for t in range(1, n):
        x[t] = min(int(np.searchsorted(cum[x[t - 1]], u[t])), p.shape[0] - 1)
    return x


def first_order_benchmark(states, n_sim=2000, seed=12345):
    """Descriptive benchmark: how large do the two discrepancy measures get
    when the data really are a first-order chain with the fitted P?

    This gives a sense of sampling noise only. It is NOT a hypothesis test and
    no p-value is claimed. Measures: weighted-mean TV (Check 2) and the largest
    absolute entry of (empirical P2 - P x P) (two-step check).
    """
    states = validate_states(states)
    p_hat = row_normalize(count_transitions(states))
    rng = np.random.default_rng(seed)
    tv_vals, gap_vals = [], []
    for _ in range(n_sim):
        sim = simulate_chain(p_hat, states.size, rng, int(states[0]))
        try:
            res = previous_state_analysis(sim)
            _, _, _, diff = two_step_analysis(sim)
        except ValueError:
            continue
        tv_vals.append(weighted_mean_tv(res["n_ki"], res["tv"]))
        gap_vals.append(float(np.abs(diff).max()))
    return np.array(tv_vals), np.array(gap_vals)


# ------------------------------------------------------------------ printing
def _fmt_matrix(m, fmt="{:8.4f}"):
    rows = []
    for i, row in enumerate(m):
        cells = ["     n/a" if np.isnan(v) else fmt.format(v) for v in row]
        rows.append(f"  {STATE_NAMES[i]:<7}" + " ".join(cells))
    header = "         " + " ".join(f"{n:>8}" for n in STATE_NAMES)
    return header + "\n" + "\n".join(rows)


def print_report(states, counts, p_one, prev, two, bench):
    print("=" * 70)
    print("P1-M2: Markov property check (daily bike demand, 3 states)")
    print("=" * 70)
    print(f"Sequence length: {states.size}  |  transitions: {states.size - 1}"
          f"  |  triples: {states.size - 2}")
    print("State counts:", dict(zip(STATE_NAMES, np.bincount(states).tolist())))

    print("\n--- Check 1: one-step transition counts ---")
    print(_fmt_matrix(counts, "{:8d}"))
    print("\nOne-step transition probabilities (row sums:",
          np.round(p_one.sum(axis=1), 6).tolist(), ")")
    print(_fmt_matrix(p_one))

    print("\n--- Check 2: P(next | current) vs P(next | current, previous) ---")
    print("(first-order probabilities here use the same n-2 triples)")
    for i in range(N_STATES):
        print(f"\nCurrent = {STATE_NAMES[i]}   "
              f"P(next | current) = {np.round(prev['p_first'][i], 3).tolist()}")
        for k in range(N_STATES):
            n = int(prev["n_ki"][k, i])
            if n == 0:
                print(f"   previous={STATE_NAMES[k]:<7} n=0   not observed "
                      "(probabilities undefined, not zero)")
            else:
                print(f"   previous={STATE_NAMES[k]:<7} n={n:<4} "
                      f"P = {np.round(prev['p_second'][k, i], 3).tolist()}  "
                      f"TV = {prev['tv'][k, i]:.3f}")
    wtv = weighted_mean_tv(prev["n_ki"], prev["tv"])
    print(f"\nWeighted mean TV distance: {wtv:.4f}")

    counts2, p_obs, p_pred, diff = two
    print("\n--- Two-step check: observed P^(2) vs P x P ---")
    print("Observed two-day counts:")
    print(_fmt_matrix(counts2, "{:8d}"))
    print("Observed P^(2):")
    print(_fmt_matrix(p_obs))
    print("Predicted P x P:")
    print(_fmt_matrix(p_pred))
    print("Observed - predicted:")
    print(_fmt_matrix(diff, "{:+8.4f}"))
    print(f"Largest absolute difference: {np.abs(diff).max():.4f}")

    tv_vals, gap_vals = bench
    print("\n--- Descriptive benchmark (simulated first-order chains, "
          "fitted P; not a hypothesis test) ---")
    print(f"Simulations used: {tv_vals.size}")
    print(f"Weighted mean TV   : observed {wtv:.4f} | simulated mean "
          f"{tv_vals.mean():.4f}, 95th percentile {np.percentile(tv_vals, 95):.4f}")
    print(f"Max |P2 - P x P|   : observed {np.abs(diff).max():.4f} | simulated mean "
          f"{gap_vals.mean():.4f}, 95th percentile {np.percentile(gap_vals, 95):.4f}")
    print("\nThese checks give empirical evidence only; they cannot prove the "
          "Markov property.")


# ------------------------------------------------------------------- figures
def make_figures(counts, p_one, prev, two, out_dir=FIG_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    # Figure 1: one-step transition probabilities annotated with counts
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(p_one, cmap="Blues", vmin=0, vmax=1)
    for i in range(N_STATES):
        for j in range(N_STATES):
            ax.text(j, i, f"{p_one[i, j]:.3f}\n(n={counts[i, j]})", ha="center",
                    va="center", color="white" if p_one[i, j] > 0.5 else "black")
    ax.set_xticks(range(N_STATES), STATE_NAMES)
    ax.set_yticks(range(N_STATES), STATE_NAMES)
    ax.set_xlabel("Next day state $X_{t+1}$")
    ax.set_ylabel("Current day state $X_t$")
    ax.set_title("Empirical one-step transition probabilities")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    paths.append(os.path.join(out_dir, "fig1_one_step_matrix.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # Figure 2: P(next | current) vs P(next | current, previous)
    fig, axes = plt.subplots(1, N_STATES, figsize=(12, 3.8), sharey=True)
    width = 0.2
    labels = ["all (first-order)"] + [f"prev={n}" for n in STATE_NAMES]
    for i, ax in enumerate(axes):
        groups = [prev["p_first"][i]] + [prev["p_second"][k, i] for k in range(N_STATES)]
        sizes = [None] + [int(prev["n_ki"][k, i]) for k in range(N_STATES)]
        for g, (probs, lab, n) in enumerate(zip(groups, labels, sizes)):
            if np.isnan(probs).any():
                continue
            name = lab if n is None else f"{lab} (n={n})"
            ax.bar(np.arange(N_STATES) + (g - 1.5) * width, probs, width, label=name)
        ax.set_xticks(range(N_STATES), STATE_NAMES)
        ax.set_title(f"Current = {STATE_NAMES[i]}")
        ax.set_xlabel("Next day state")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Probability")
    fig.suptitle("Does the previous day change the next-day distribution?")
    fig.tight_layout()
    paths.append(os.path.join(out_dir, "fig2_previous_state_dependency.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # Figure 3: observed two-step vs P x P
    _, p_obs, p_pred, _ = two
    fig, axes = plt.subplots(1, N_STATES, figsize=(11, 3.6), sharey=True)
    for i, ax in enumerate(axes):
        x = np.arange(N_STATES)
        ax.bar(x - 0.2, p_obs[i], 0.4, label="observed $P^{(2)}$")
        ax.bar(x + 0.2, p_pred[i], 0.4, label="predicted $P \\times P$")
        ax.set_xticks(x, STATE_NAMES)
        ax.set_title(f"$X_t$ = {STATE_NAMES[i]}")
        ax.set_xlabel("State at $t+2$")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Probability")
    fig.suptitle("Two-day transitions: observed vs first-order prediction")
    fig.tight_layout()
    paths.append(os.path.join(out_dir, "fig3_two_step_comparison.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------- main
def main():
    for path in (STATES_PATH, DAY_PATH):
        if not os.path.isfile(path):
            sys.exit(f"Error: '{path}' not found. Run from the repository root.")
    try:
        states = validate_states(np.load(STATES_PATH), expected_length=EXPECTED_LENGTH)
        validate_against_day_csv(states, pd.read_csv(DAY_PATH))
        if tuple(np.bincount(states, minlength=N_STATES)) != EXPECTED_COUNTS:
            raise ValueError("state counts differ from M1's verified 244/244/243")
    except (ValueError, OSError) as err:
        sys.exit(f"Validation failed: {err}")

    counts, p_one = one_step_analysis(states)
    prev = previous_state_analysis(states)
    two = two_step_analysis(states)
    bench = first_order_benchmark(states)
    print_report(states, counts, p_one, prev, two, bench)
    paths = make_figures(counts, p_one, prev, two)
    print("\nFigures saved:", *paths, sep="\n  ")


if __name__ == "__main__":
    main()
