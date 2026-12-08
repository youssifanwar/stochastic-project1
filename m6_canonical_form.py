"""
Project 1 - M6: Canonical Form & Fundamental Matrix N (R5)

The daily bike-sharing chain has no natural absorbing state, so (as the
project brief allows) High demand (state 2) is made the absorbing target:
row 2 of P is replaced by [0, 0, 1]. The modified matrix is written in
canonical form

        P_abs = [ Q  R ]        Q: transient -> transient (Low, Medium)
                [ 0  I ]        R: transient -> absorbing  (High)

and the fundamental matrix N = (I - Q)^(-1) is computed.

M7 consumes (N, R):  B = N @ R  and  t = N @ 1.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from m5_steady_state import load_transition_matrix, validate_transition_matrix

TRANSIENT_LABELS = ["Low (<= 3,740)", "Medium (3,741-5,312)"]
TARGET_LABEL = "High (> 5,312)"


def make_absorbing(P: np.ndarray, target: int = 2) -> np.ndarray:
    """Return a copy of P where `target` is absorbing (row = e_target)."""
    P = validate_transition_matrix(P)
    n = P.shape[0]
    if not 0 <= target < n:
        raise ValueError(f"target must be in 0..{n - 1}, got {target}.")
    P_abs = P.copy()
    P_abs[target, :] = 0.0
    P_abs[target, target] = 1.0
    return P_abs


def canonical_form(P: np.ndarray, target: int = 2):
    """
    Reorder states so transient ones come first and the absorbing one last.
    Returns (P_canon, Q, R, order) where `order` lists the original state
    indices in canonical order. For target = 2 the order is [0, 1, 2], so
    P_canon equals P_abs.
    """
    P_abs = make_absorbing(P, target)
    n = P_abs.shape[0]
    order = [i for i in range(n) if i != target] + [target]
    P_canon = P_abs[np.ix_(order, order)]
    k = n - 1
    Q = P_canon[:k, :k]
    R = P_canon[:k, k:]
    return P_canon, Q, R, order


def fundamental_matrix(Q: np.ndarray) -> np.ndarray:
    """N = (I - Q)^(-1). Raises if I - Q is singular (no absorption)."""
    Q = np.asarray(Q, dtype=float)
    A = np.eye(Q.shape[0]) - Q
    if abs(np.linalg.det(A)) < 1e-12:
        raise ValueError("I - Q is singular: absorption is not guaranteed.")
    return np.linalg.inv(A)


def run_canonical_analysis(states_path: str = "states.npy", target: int = 2) -> dict:
    """Full M6 pipeline. The returned (N, R) can be passed straight to M7."""
    _, P = load_transition_matrix(states_path)
    P_canon, Q, R, order = canonical_form(P, target)
    N = fundamental_matrix(Q)
    # Sanity check: N = I + Q + Q^2 + ... (expected visits to each transient state)
    series = np.zeros_like(Q)
    q_power = np.eye(Q.shape[0])
    for _ in range(2000):
        series += q_power
        q_power = q_power @ Q
    return {
        "P": P, "P_canon": P_canon, "Q": Q, "R": R, "N": N,
        "order": order, "series_error": float(np.max(np.abs(series - N))),
    }


def plot_fundamental_matrix(
    N: np.ndarray,
    out_path: str = str(Path("figures") / "m6" / "fig1_fundamental_matrix.png"),
) -> str:
    """Heatmap of N: expected visits to column state before reaching High."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(N, cmap="Blues")
    k = N.shape[0]
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{N[i, j]:.3f}", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="white" if N[i, j] > N.max() * 0.6 else "black")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(TRANSIENT_LABELS, fontsize=9)
    ax.set_yticklabels(TRANSIENT_LABELS, fontsize=9)
    ax.set_xlabel("Visited state j")
    ax.set_ylabel("Starting state i")
    ax.set_title(f"Fundamental Matrix N = (I - Q)^-1\nExpected days in j before first {TARGET_LABEL} day")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    res = run_canonical_analysis()
    np.set_printoptions(precision=6, suppress=True)

    print("=== Original P ===")
    print(res["P"])
    print("\n=== Canonical form P_abs (High made absorbing) ===")
    print(res["P_canon"])
    print("\n=== Q (transient -> transient) ===")
    print(res["Q"])
    print("\n=== R (transient -> absorbing) ===")
    print(res["R"])
    print("\n=== N = (I - Q)^(-1) ===")
    print(res["N"])
    print(f"\nCheck N = I + Q + Q^2 + ...  max error: {res['series_error']:.2e}")

    N = res["N"]
    print("\n=== Meaning of N[i, j]: expected days spent in j, starting from i, "
          "before the first High day ===")
    for i, a in enumerate(TRANSIENT_LABELS):
        for j, b in enumerate(TRANSIENT_LABELS):
            print(f"  N[{i},{j}] start {a:<22} -> time in {b:<22}: {N[i, j]:.3f}")

    print(f"\nSaved figure to: {plot_fundamental_matrix(N)}")
