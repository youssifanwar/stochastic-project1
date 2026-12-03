"""P1-M8: Workday vs. Non-working-day subgroup comparison (built on M3 and M5).

"Non-working" = workingday == 0 in day.csv (Saturdays, Sundays and weekday holidays).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from m3_transition_matrix import build_transition_matrix
from m5_steady_state import compute_steady_state, verify_steady_state

LABELS = ["Low", "Medium", "High"]


def split_counts(states, is_workday):
    """Count transitions s_t -> s_t+1, split by the type of the CURRENT day t.

    Returns (workday_counts, nonworkday_counts), each a 3x3 int64 matrix.
    """
    states = np.asarray(states)
    is_workday = np.asarray(is_workday)
    if len(states) != len(is_workday):
        raise ValueError("states and is_workday must have the same length")

    work = np.zeros((3, 3), dtype=np.int64)
    wknd = np.zeros((3, 3), dtype=np.int64)
    for t in range(len(states) - 1):
        target = work if is_workday[t] == 1 else wknd
        target[states[t], states[t + 1]] += 1
    return work, wknd


def counts_to_P(counts, name):
    """Row-normalize a count matrix into a transition matrix."""
    counts = np.asarray(counts)
    totals = counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError(f"{name}: a state has no outgoing transitions {totals.ravel()}.")
    return counts / totals


def main():
    # ---------- 1. Load data ----------
    df = pd.read_csv("day.csv").sort_values("instant").reset_index(drop=True)
    states = np.load("states.npy")                    # M1's output
    assert len(states) == len(df), "states.npy and day.csv must match in length/order"
    assert (np.diff(df["instant"].values) == 1).all(), "day.csv must be consecutive days"

    # ---------- 2. Baseline from M3 (all days) ----------
    counts_all, P_all = build_transition_matrix(states)

    # ---------- 3. Split by current-day type ----------
    counts_work, counts_wknd = split_counts(states, df["workingday"].values)
    assert np.array_equal(counts_work + counts_wknd, counts_all)   # must match M3

    results = {
        "All days": {"counts": counts_all, "P": P_all},
        "Workday": {"counts": counts_work, "P": counts_to_P(counts_work, "Workday")},
        "Non-working": {"counts": counts_wknd, "P": counts_to_P(counts_wknd, "Non-working")},
    }

    # ---------- 4. Steady states from M5 ----------
    for name, r in results.items():
        r["pi"] = compute_steady_state(r["P"])
        chk = verify_steady_state(r["P"], r["pi"], power=100)
        print(f"\n=== {name} ({int(r['counts'].sum())} transitions) ===")
        print("Counts:\n", r["counts"])
        print("P:\n", np.round(r["P"], 4))
        print("pi:", {k: round(float(v), 4) for k, v in zip(LABELS, r["pi"])})
        print("M5 checks passed:", chk["all_passed"])

    # ---------- 5. Comparison tables ----------
    steady_table = pd.DataFrame({k: v["pi"] for k, v in results.items()}, index=LABELS).round(4)
    persist_table = pd.DataFrame(
        {k: np.diag(v["P"]) for k, v in results.items()}, index=LABELS
    ).round(4)
    print("\nSteady-state share:\n", steady_table)
    print("\nPersistence (diagonal of P):\n", persist_table)
    print("\nHigh-share difference (Workday - Non-working): "
          f"{steady_table.loc['High', 'Workday'] - steady_table.loc['High', 'Non-working']:.4f}")
    steady_table.to_csv("p1_subgroup_steady_state.csv")
    persist_table.to_csv("p1_subgroup_persistence.csv")

    # ---------- 6. Side-by-side bar chart ----------
    x = np.arange(3)
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - w / 2, steady_table["Workday"], w, label="Workday")
    b2 = ax.bar(x + w / 2, steady_table["Non-working"], w, label="Non-working day")
    ax.bar_label(b1, fmt="%.2f", padding=2)
    ax.bar_label(b2, fmt="%.2f", padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("Demand state")
    ax.set_ylabel("Long-run proportion of days")
    ax.set_title("Steady-State Daily Demand: Workdays vs. Non-working Days")
    ax.set_ylim(0, 0.48)                       # room for bar labels and legend
    ax.legend()
    plt.tight_layout()
    plt.savefig("p1_subgroup.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()