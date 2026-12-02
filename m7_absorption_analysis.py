"""
Project 1 - M7: Absorption Probabilities & Expected Steps (R5)
Computes the absorption probability matrix B = N @ R and the expected
number of steps until absorption t = N @ 1, where High demand (state 2)
is set as the absorbing target state.

Accepts (N, R) directly from M6, or falls back to building them from
states.npy via M5/M2 helpers so this module runs standalone.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from m5_steady_state import load_transition_matrix

TRANSIENT_LABELS = ["Low (<= 3,740)", "Medium (3,741-5,312)"]
TARGET_LABEL = "High (> 5,312)"


def _fallback_canonical_and_N(
    P: np.ndarray, absorbing_state: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fallback for M6: make `absorbing_state` absorbing, partition into Q and R,
    and compute the fundamental matrix N = (I - Q)^(-1).
    """
    P_abs = np.asarray(P, dtype=float).copy()
    n = P_abs.shape[0]
    transient_idx = [i for i in range(n) if i != absorbing_state]
    order = transient_idx + [absorbing_state]

    P_abs[absorbing_state, :] = 0.0
    P_abs[absorbing_state, absorbing_state] = 1.0
    P_canon = P_abs[np.ix_(order, order)]

    k = len(transient_idx)
    Q = P_canon[:k, :k]
    R = P_canon[:k, k:]
    N = np.linalg.inv(np.eye(k) - Q)
    return Q, R, N


def compute_absorption_probabilities(N: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Compute B = N @ R and verify every row sums to 1.0."""
    N = np.asarray(N, dtype=float)
    R = np.asarray(R, dtype=float)
    B = N @ R
    if not np.allclose(B.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Rows of absorption matrix B = N @ R must sum to 1.0.")
    return B


def compute_expected_steps(N: np.ndarray) -> np.ndarray:
    """Compute expected steps until absorption t = N @ 1 (as a 1-D vector)."""
    N = np.asarray(N, dtype=float)
    ones = np.ones((N.shape[1], 1), dtype=float)
    t = N @ ones
    return t.ravel()


def run_absorption_analysis(
    N: np.ndarray | None = None,
    R: np.ndarray | None = None,
    states_path: str = "states.npy",
) -> dict:
    """Run full M7 absorption analysis using M6's (N, R) or standalone fallback."""
    if N is None or R is None:
        _, P = load_transition_matrix(states_path)
        Q, R, N = _fallback_canonical_and_N(P, absorbing_state=2)
    else:
        Q = None

    B = compute_absorption_probabilities(N, R)
    t = compute_expected_steps(N)
    return {"Q": Q, "R": R, "N": N, "B": B, "t": t}


def plot_expected_steps(
    t: np.ndarray,
    out_path: str = os.path.join("figures", "m7", "fig1_expected_steps.png"),
) -> str:
    """Save a bar chart of expected days until first reaching High demand."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    x = np.arange(len(t))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bars = ax.bar(x, t, width=0.45, color=["#2b6cb0", "#0f766e"])
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.3,
            f"{h:.2f} days",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(TRANSIENT_LABELS)
    ax.set_ylabel("Expected Steps (Days)")
    ax.set_title(f"Project 1 (M7): Expected Days Until First {TARGET_LABEL} Day")
    ax.set_ylim(0, max(t) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    res = run_absorption_analysis(states_path="states.npy")
    N, B, t = res["N"], res["B"], res["t"]

    print("=== Fundamental Matrix N = (I - Q)^(-1) ===")
    print(np.round(N, 6))

    print("\n=== Absorption Probabilities B = N @ R ===")
    for label, b_val in zip(TRANSIENT_LABELS, B[:, 0]):
        print(f"  Starting in {label:<22}: P(reach High) = {b_val:.6f}")

    print("\n=== Expected Steps Until First High-Demand Day (t = N @ 1) ===")
    for label, steps in zip(TRANSIENT_LABELS, t):
        print(f"  Starting in {label:<22}: {steps:.2f} days")

    fig_path = plot_expected_steps(t)
    print(f"\nSaved figure to: {fig_path}")