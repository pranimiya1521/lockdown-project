"""
01_main_experiment.py - MAIN FIGURE (slide: "Waiting longer means fewer lockdowns")

Question: how does the number of days X with no new case (before we open again)
change the number of lockdowns, the total days in lockdown and the share infected?

Output (in results/):
  simple_main.png       three panels against X; each dot = one run, black line = median
  simple_runs.csv       one row per run and X
  reference_runs.csv    the reference case (no lockdown)
Run: python 01_main_experiment.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lockdown_model import OUT, R0, WAIT, NO_LOCKDOWN, run_many

X_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 20]   # X = days with no new case before opening

# ---- reference case: the same epidemic without any lockdown
ref = run_many(NO_LOCKDOWN)
print("No lockdown: infected %.1f%%  early extinction %.1f%% (1/R0 = %.1f%%)"
      % (ref.infected_pct.median(), 100 * ref.attrs["extinct_share"], 100 / R0))

# ---- wait rule for every X (200 runs each)
frames = []
for X in X_VALUES:
    d = run_many(WAIT, wait=X)
    d.insert(0, "X", X)
    frames.append(d)
    print("X=%2d  lockdowns(median)=%5.1f  exactly1=%3.0f%%  days=%6.0f  infected=%.1f%%" % (
        X, d.lockdowns.median(), 100 * (d.lockdowns == 1).mean(),
        d.lockdown_days.median(), d.infected_pct.median()))
df = pd.concat(frames)
df.to_csv(OUT / "simple_runs.csv", index=False)
ref.to_csv(OUT / "reference_runs.csv", index=False)

# ---- figure: dots = single runs (jittered sideways so they don't overlap), line = median
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
panels = [("lockdowns", "Number of lockdowns"),
          ("lockdown_days", "Days in lockdown (total)"),
          ("infected_pct", "Share of Bern infected (%)")]
for a, (col, title) in zip(ax, panels):
    for i, X in enumerate(X_VALUES):
        y = df[df.X == X][col]
        a.scatter(i + rng.uniform(-.25, .25, len(y)), y, s=3, alpha=.3, color="C0")
        a.hlines(y.median(), i - .35, i + .35, color="k")
    a.set_xticks(range(len(X_VALUES))); a.set_xticklabels(X_VALUES)
    a.set_yscale("log"); a.set_xlabel("X = days with no new case"); a.set_title(title)
# dashed line: the share infected without any lockdown
ax[2].axhline(ref.infected_pct.median(), ls="--", c="gray")
ax[2].text(0, ref.infected_pct.median() * 1.08, "No lockdown", fontsize=8, color="gray")
plt.tight_layout()
plt.savefig(OUT / "simple_main.png", dpi=150)
plt.close()
