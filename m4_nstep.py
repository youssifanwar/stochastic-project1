"""
Project 1 - M4: n-Step Behavior pi * P^n (R3)
Computes pi_0 @ P^n for n = 2, 3, 50, records selected n-step transition
probabilities P^n_ij, and plots state probabilities for n = 1..25.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from m5_steady_state import load_transition_matrix, validate_transition_matrix

STATE_NAMES = ["Low", "Medium", "High"]


def matrix_power(P: np.ndarray, n: int) -> np.ndarray:
    """From-scratch P^n by repeated squaring (matches np.linalg.matrix_power)."""
    P = validate_transition_matrix(P)
    if n < 0 or int(n) != n:
        raise ValueError("n must be a non-negative integer.")
    result = np.eye(P.shape[0])
    base = P.copy()
    n = int(n)
    while n:
        if n & 1:
            result = result @ base
        base = base @ base
        n >>= 1
    return result


def n_step_distribution(pi0: np.ndarray, P: np.ndarray, n: int) -> np.ndarray:
    """Return pi_0 @ P^n."""
    pi0 = np.asarray(pi0, dtype=float)
    if pi0.shape != (P.shape[0],) or not np.isclose(pi0.sum(), 1.0) or np.any(pi0 < 0):
        raise ValueError("pi0 must be a probability vector matching P.")
    return pi0 @ matrix_power(P, n)


def evolution(pi0: np.ndarray, P: np.ndarray, n_max: int = 25) -> np.ndarray:
    """Rows n=1..n_max of pi_0 @ P^n, built iteratively."""
    P = validate_transition_matrix(P)
    pi = np.asarray(pi0, dtype=float)
    if pi.shape != (P.shape[0],) or not np.isclose(pi.sum(), 1.0) or np.any(pi < 0):
        raise ValueError("pi0 must be a probability vector matching P.")
    if n_max < 1 or int(n_max) != n_max:
        raise ValueError("n_max must be a positive integer.")
    out = []
    for _ in range(int(n_max)):
        pi = pi @ P
        out.append(pi)
    return np.array(out)


def plot_evolution(traj, pi_inf, out_path=str(Path("figures") / "m4" / "fig1_nstep_evolution.png")):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, traj.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, name in enumerate(STATE_NAMES):
        line, = ax.plot(steps, traj[:, k], marker="o", ms=3, label=f"P(state = {name})")
        ax.axhline(pi_inf[k], color=line.get_color(), ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Step n")
    ax.set_ylabel("Probability")
    ax.set_title("n-step state probabilities, start in Low (dashed = P^50 limit)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    states, P = load_transition_matrix("states.npy")
    np.set_printoptions(precision=4, suppress=True)
    print("P =\n", P)
    pi0 = np.array([1.0, 0.0, 0.0])  # start in Low demand
    print("\npi_0 =", pi0)
    for n in (2, 3, 50):
        Pn = matrix_power(P, n)
        assert np.allclose(Pn, np.linalg.matrix_power(P, n))
        print(f"\nn = {n}: pi_0 @ P^{n} = {pi0 @ Pn}")
    print("\nSelected n-step transition probabilities:")
    for n in (2, 3, 50):
        Pn = matrix_power(P, n)
        for i, j in [(0, 0), (0, 2), (2, 0), (1, 1)]:
            print(f"  P^{n}[{STATE_NAMES[i]} -> {STATE_NAMES[j]}] = {Pn[i, j]:.4f}")
    traj = evolution(pi0, P, 25)
    assert np.allclose(traj[1], n_step_distribution(pi0, P, 2))
    print("\nFigure:", plot_evolution(traj, matrix_power(P, 50)[0]))
    print("Distance of pi_0 P^n to P^50 limit: n=5 %.4f, n=10 %.4f, n=25 %.6f" % tuple(
        np.abs(traj[n - 1] - matrix_power(P, 50)[0]).max() for n in (5, 10, 25)))
