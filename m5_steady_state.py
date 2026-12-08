"""
Project 1 - M5: Steady-State Distribution (R4)
Computes the exact steady-state distribution pi of the 3-state daily
bike-sharing Markov chain via the linear system (P^T - I) * pi = 0
with sum(pi) = 1, and verifies convergence against P^100.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from m2_markov_check import count_transitions, row_normalize

STATE_LABELS = ["Low (<= 3,740)", "Medium (3,741-5,312)", "High (> 5,312)"]


def validate_transition_matrix(P: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Validate that P is a square, row-stochastic matrix."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"Transition matrix P must be square, got shape {P.shape}.")
    if np.any(P < -tol) or np.any(np.isnan(P)):
        raise ValueError("Transition matrix P must contain non-negative finite entries.")
    if not np.allclose(P.sum(axis=1), 1.0, atol=tol):
        raise ValueError("Each row of transition matrix P must sum to 1.0.")
    return P


def compute_steady_state(P: np.ndarray) -> np.ndarray:
    """
    Solve for the exact steady-state distribution pi satisfying pi @ P = pi
    and sum(pi) = 1 using the linear system (P.T - I) * pi = 0.
    """
    P = validate_transition_matrix(P)
    n = P.shape[0]

    A = P.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0

    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Steady-state system is singular (chain may not have a unique stationary distribution).") from exc


def verify_steady_state(
    P: np.ndarray, pi: np.ndarray, power: int = 100, tol: float = 1e-8
) -> dict:
    """
    Verify pi @ P == pi, sum(pi) == 1, and agreement with every row of P^power.
    """
    P = validate_transition_matrix(P)
    pi = np.asarray(pi, dtype=float)

    pi_P = pi @ P
    pi_P_diff = float(np.max(np.abs(pi_P - pi)))
    sum_ok = bool(np.isclose(pi.sum(), 1.0, atol=tol))
    invariance_ok = bool(np.allclose(pi_P, pi, atol=tol))

    P_power = np.linalg.matrix_power(P, power)
    expected_rows = np.tile(pi, (P.shape[0], 1))
    power_diff = float(np.max(np.abs(P_power - expected_rows)))
    power_ok = bool(np.allclose(P_power, expected_rows, atol=tol))

    return {
        "power": power,
        "sum_ok": sum_ok,
        "invariance_ok": invariance_ok,
        "power_ok": power_ok,
        "pi_P_max_diff": pi_P_diff,
        "power_max_diff": power_diff,
        "P_power": P_power,
        "all_passed": sum_ok and invariance_ok and power_ok,
    }


def plot_steady_state(
    pi: np.ndarray,
    empirical: np.ndarray | None = None,
    out_path: str = str(Path("figures") / "m5" / "fig1_steady_state.png"),
) -> str:
    """Save a bar chart of the steady-state distribution (with optional empirical comparison)."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(pi))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if empirical is not None:
        width = 0.36
        bars1 = ax.bar(x - width / 2, pi * 100, width, label="Steady-State (π)", color="#2b6cb0")
        bars2 = ax.bar(
            x + width / 2, empirical * 100, width, label="Empirical (day.csv)", color="#a0aec0"
        )
        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.legend()
    else:
        bars = ax.bar(x, pi * 100, width=0.5, color="#2b6cb0")
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(STATE_LABELS)
    ax.set_ylabel("Percentage of Days (%)")
    ax.set_title("Long-Run Steady-State Demand Distribution")
    ax.set_ylim(0, max(pi.max(), empirical.max() if empirical is not None else 0) * 100 + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def load_transition_matrix(states_path: str = "states.npy") -> tuple[np.ndarray, np.ndarray]:
    """Load states.npy and build the 3x3 transition matrix P using M2's helpers."""
    states = np.load(states_path)
    counts = count_transitions(states)
    P = row_normalize(counts)
    return states, P


if __name__ == "__main__":
    states, P = load_transition_matrix("states.npy")
    pi = compute_steady_state(P)
    checks = verify_steady_state(P, pi, power=100)

    empirical = np.bincount(states, minlength=3) / len(states)

    print("=== Transition Matrix P (from states.npy) ===")
    print(np.round(P, 6))

    print("\n=== Exact Steady-State Distribution (pi) ===")
    for label, p_val, e_val in zip(STATE_LABELS, pi, empirical):
        print(f"  {label:<22}: pi = {p_val:.6f} ({p_val * 100:5.2f}%) | empirical = {e_val * 100:5.2f}%")

    print("\n=== Verification Checks ===")
    print(f"  sum(pi) == 1.0          : {checks['sum_ok']} (sum = {pi.sum():.12f})")
    print(f"  pi @ P == pi            : {checks['invariance_ok']} (max diff = {checks['pi_P_max_diff']:.2e})")
    print(f"  P^{checks['power']} rows == pi       : {checks['power_ok']} (max diff = {checks['power_max_diff']:.2e})")

    print(f"\n=== P^{checks['power']} ===")
    print(np.round(checks["P_power"], 6))

    fig_path = plot_steady_state(pi, empirical=empirical)
    print(f"\nSaved figure to: {fig_path}")