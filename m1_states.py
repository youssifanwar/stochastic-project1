"""P1-M1: Load day.csv and discretize daily bike rentals into Low/Medium/High states."""

from pathlib import Path
import numpy as np
import pandas as pd

LOW_LIMIT = 3740
HIGH_LIMIT = 5312


def discretize_demand(cnt, low_limit: int = LOW_LIMIT, high_limit: int = HIGH_LIMIT) -> np.ndarray:
    """Map daily rental counts to 0 (Low), 1 (Medium), 2 (High)."""
    cnt = np.asarray(cnt)
    return np.select([cnt <= low_limit, cnt <= high_limit], [0, 1], default=2).astype(int)


def load_and_discretize(csv_path: str | Path = "day.csv"):
    """Load day.csv sorted by date and return (df, states, workingday)."""
    df = pd.DataFrame(pd.read_csv(csv_path)).sort_values("dteday").reset_index(drop=True)
    states = discretize_demand(df["cnt"].to_numpy())
    workingday = df["workingday"].to_numpy(dtype=int)
    return df, states, workingday


if __name__ == "__main__":
    data, states, workingday = load_and_discretize("day.csv")
    print("rows, cols:", data.shape)
    print("missing in cnt:", data["cnt"].isnull().sum())
    print("min and max:", data["cnt"].min(), data["cnt"].max())
    print("how many days in each state:", np.bincount(states, minlength=3))
    np.save("states.npy", states)
    np.save("workingday.npy", workingday)
