"""
02_example_runs.py - EXAMPLE SIMULATION (slide: "Reopening too early allows the epidemic to return")

One illustrative run each for: no lockdown, open after 1 quiet day, open after 7 quiet days.
Red bars = new cases per day, blue shading = lockdown. First 400 days.
Each example is the first run (seed 0, 1, 2, ...) that takes off and has a lockdown.

Output: results/simple_examples.png
Run: python 02_example_runs.py
"""
import numpy as np
import matplotlib.pyplot as plt

from lockdown_model import OUT, WAIT, NO_LOCKDOWN, get_run

DAYS = 400
examples = [("No lockdown", get_run(NO_LOCKDOWN)),
            ("Open after 1 day with no new case", get_run(WAIT, 1)),
            ("Open after 7 days with no new case", get_run(WAIT, 7))]

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for ax, (title, run) in zip(axes, examples):
    cases, locked = run["cases"][:DAYS], run["locked"][:DAYS]
    ax.bar(np.arange(len(cases)), cases, color="firebrick", width=1.0)
    # shade the days in lockdown over the full height of the panel
    ax.fill_between(np.arange(len(locked)), 0, cases.max(), where=locked, step="mid",
                    color="steelblue", alpha=0.25, label="Lockdown")
    ax.set_title("%s (%.1f%% infected)" % (title, run["infected_pct"]), loc="left", fontsize=10)
    ax.set_ylabel("New cases per day")
    print("%-40s seed %d  lockdowns %d  infected %.1f%%"
          % (title, run["seed"], run["n_lock"], run["infected_pct"]))
axes[-1].set_xlabel("Day"); axes[-1].set_xlim(0, DAYS)
axes[1].legend(loc="upper right")
plt.tight_layout()
plt.savefig(OUT / "simple_examples.png", dpi=150)
plt.close()
