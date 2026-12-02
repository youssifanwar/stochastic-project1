import numpy as np
import pandas as pd

# read the daily data and sort it by date
data = pd.read_csv("day.csv")
data = data.sort_values("dteday")

# check the data
print("rows, cols:", data.shape)
print("missing in cnt:", data["cnt"].isnull().sum())
print("min and max:", data["cnt"].min(), data["cnt"].max())

# 0 = low (<= 3740), 1 = medium (3741 to 5312), 2 = high (> 5312)
low_limit = 3740
high_limit = 5312
states = np.zeros(len(data), dtype=int)
for i, c in enumerate(data["cnt"]):
    if c <= low_limit:
        states[i] = 0
    elif c <= high_limit:
        states[i] = 1
    else:
        states[i] = 2

print("how many days in each state:", np.bincount(states))
np.save("states.npy", states)
np.save("workingday.npy", data["workingday"].values)
