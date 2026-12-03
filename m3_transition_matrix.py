"""P1-M3 (R2): Estimate one-day transitions and draw the state diagram."""

from pathlib import Path

import numpy as np

from m2_markov_check import N_STATES, STATE_NAMES, validate_states


def _validate_probabilities(P):
    """Check the shape and entries of the three-state probability matrix."""
    P = np.asarray(P)
    if P.shape != (N_STATES, N_STATES):
        raise ValueError(f"P must have shape ({N_STATES}, {N_STATES})")
    if P.dtype.kind not in "iuf" or not np.isfinite(P).all() or np.any((P < 0) | (P > 1)):
        raise ValueError("P must contain finite real probabilities in [0, 1]")
    return P


def build_transition_matrix(states):
    """Return int64 counts and float64 probabilities ordered Low, Medium, High.

    Row i represents the current state and column j represents the next state.
    The caller must supply chronological, consecutive observations. Raise
    ValueError for an invalid sequence or a state with no outgoing observations,
    since that state's empirical transition probabilities cannot be estimated.
    The input sequence is left unchanged.
    """
    states = validate_states(states)
    counts = np.zeros((N_STATES, N_STATES), dtype=np.int64)

    # Each pair contributes once. The last day has no following observation.
    for t in range(len(states) - 1):
        i = states[t]
        j = states[t + 1]
        counts[i, j] += 1

    row_totals = counts.sum(axis=1, keepdims=True)
    missing = np.flatnonzero(row_totals[:, 0] == 0)
    if missing.size:
        names = ", ".join(f"{STATE_NAMES[i]} ({i})" for i in missing)
        raise ValueError(f"No observed outgoing transitions for {names}. "
                         "Empirical transition probabilities cannot be estimated.")

    # Divide by each current state's own outgoing total to get P(next | current).
    P = counts / row_totals
    assert counts.shape == (N_STATES, N_STATES)
    assert counts.dtype == np.int64 and np.all(counts >= 0)
    assert counts.sum() == len(states) - 1
    _validate_probabilities(P)
    assert np.allclose(P.sum(axis=1), 1.0)
    return counts, P


def plot_state_diagram(P, out_path="figures/m3/fig1_state_diagram.png"):
    """Save the one-day diagram as a 300 DPI PNG and return its path as a string."""
    P = _validate_probabilities(P)
    if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Each row of P must sum to 1")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch
    from matplotlib.path import Path as ArrowPath

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    centers = np.array([[-2.05, -1.0], [0.0, 1.85], [2.05, -1.0]])
    midpoint = centers.mean(axis=0)
    radius = 0.50
    blue = "#2b6cb0"
    ink = "#183654"
    fig, ax = plt.subplots(figsize=(9, 7))
    try:
        for i, start in enumerate(centers):
            for j, end in enumerate(centers):
                probability = P[i, j]
                if probability == 0:
                    continue

                if i == j:
                    # Bend the loop outwards, away from the other states.
                    outward = start - midpoint
                    outward /= np.linalg.norm(outward)
                    tangent = np.array([-outward[1], outward[0]])
                    vertices = [
                        start + radius * (0.55 * outward - 0.835 * tangent),
                        start + 1.40 * outward - 0.84 * tangent,
                        start + 1.40 * outward + 0.84 * tangent,
                        start + radius * (0.55 * outward + 0.835 * tangent),
                    ]
                    curve = ArrowPath(vertices, [ArrowPath.MOVETO] + [ArrowPath.CURVE4] * 3)
                    label = start + 1.40 * outward
                else:
                    # The normal reverses with direction, separating opposite arrows.
                    direction = (end - start) / np.linalg.norm(end - start)
                    normal = np.array([-direction[1], direction[0]])
                    middle = (start + end) / 2
                    vertices = [
                        start + radius * (0.92 * direction + 0.392 * normal),
                        middle + 0.49 * normal,
                        end + radius * (-0.92 * direction + 0.392 * normal),
                    ]
                    curve = ArrowPath(vertices, [ArrowPath.MOVETO] + [ArrowPath.CURVE3] * 2)
                    label = middle + 0.62 * normal

                ax.add_patch(FancyArrowPatch(path=curve, arrowstyle="-|>", mutation_scale=16,
                                             color=blue, linewidth=1.8, zorder=2))
                ax.text(*label, f"{probability:.4f}", ha="center", va="center", fontsize=11,
                        color=ink, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})

        for i, center in enumerate(centers):
            ax.add_patch(Circle(center, radius, facecolor="#eaf2fa", edgecolor=blue,
                                linewidth=1.8, zorder=1))
            ax.text(*center, f"{STATE_NAMES[i]} ({i})", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=ink)

        ax.set(xlim=(-3.6, 3.6), ylim=(-2.12, 3.33), aspect="equal")
        ax.axis("off")
        fig.suptitle("Project 1 (M3): Daily Demand State Transitions", fontsize=17,
                     fontweight="bold", color=ink, y=0.95)
        fig.text(0.5, 0.89, "Capital Bikeshare  |  One step = one day", ha="center",
                 fontsize=11, color="#4a647c")
        fig.subplots_adjust(left=0.05, right=0.95, top=0.86, bottom=0.055)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)
    return str(out_path)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    states = np.load(here / "states.npy", allow_pickle=False)
    counts, P = build_transition_matrix(states)
    print("Days:", states.size)
    print("State frequencies:", np.bincount(states, minlength=N_STATES))
    print("Total transitions:", counts.sum())
    print("Transition counts (current state -> next state):\n", counts)
    print("Outgoing row totals:", counts.sum(axis=1))
    print("Transition matrix P:\n", np.round(P, 6))
    print("Row sums:", P.sum(axis=1))
    print("Saved figure:", plot_state_diagram(P, here / "figures/m3/fig1_state_diagram.png"))
