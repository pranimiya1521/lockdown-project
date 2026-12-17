"""
03_parameter_scans.py - ROBUSTNESS (slide: "Do the results change with other numbers?")

Changes ONE parameter at a time (lockdown strength c, R0, closing threshold) and records
lockdowns, lockdown days and share infected for several X (days with no new case).

Output (in results/):
  scan_c.csv, scan_r0.csv, scan_threshold.csv   the numbers
  scan_c.png, scan_r0.png, scan_threshold.png   full scans, all X (3 panels each)
  simple_robustness.png                         the slide figure: X = 3 and X = 7 only
Takes about 1 to 3 minutes with numba. Quick test: LOCKDOWN_RUNS=20 python 03_parameter_scans.py
Run: python 03_parameter_scans.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lockdown_model import OUT, R0, C, THR_PER_100K, WAIT, run_many

XS = [1, 3, 7, 10, 14]                     # values of X to compare

# values to scan (change freely; the baseline values 2.7 / 0.74 / 100 should stay in the lists)
C_VALUES   = [0.5, 0.6, 0.7, 0.74, 0.8, 0.9]
R0_VALUES  = [2.2, 2.7, 3.2, 3.6]
THR_VALUES = [25, 50, 100, 200, 400]


def scan(name, values, kw):
    """Run every value x every X. `kw` is the keyword of run_many to change ('c', 'r0' or 'thr').
    For each setting we keep the median and the 10th / 90th percentile over the runs."""
    out = []
    for v in values:
        for X in XS:
            d = run_many(WAIT, wait=X, **{kw: v})
            row = dict(param=name, value=v, X=X)
            for col, key in [("lockdowns", "lockdowns"), ("lockdown_days", "days"), ("infected_pct", "infected")]:
                row[key] = d[col].median()
                row[key + "_lo"] = np.percentile(d[col], 10)
                row[key + "_hi"] = np.percentile(d[col], 90)
            out.append(row)
    return pd.DataFrame(out)


def plot_scan(df, xlabel, baseline, title, fname):
    """Three panels (lockdowns, days, infected); one line per X; dotted line = baseline value."""
    metrics = [("lockdowns", "Number of lockdowns"), ("days", "Days in lockdown (total)"),
               ("infected", "Share of Bern infected (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (m, lab) in zip(axes, metrics):
        for X in XS:
            d = df[df.X == X]
            ax.errorbar(d.value, d[m], yerr=[d[m] - d[m + "_lo"], d[m + "_hi"] - d[m]],
                        marker="o", capsize=2, label=f"X = {X}")
        ax.axvline(baseline, ls=":", c="gray")
        ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_title(lab)
    axes[0].legend(title="days with no case")
    fig.suptitle(title + "  (median and 10-90% range of the runs; dotted line = baseline)")
    plt.tight_layout(); plt.savefig(OUT / fname, dpi=150); plt.close()


def plot_slide(dfs):
    """The slide figure: columns = parameters, rows = lockdowns / infected, X = 3 and X = 7 only.
    Only the values shown on the slide are used (all of them are part of the scans above)."""
    cols = [("c", dfs["c"], [0.5, 0.6, 0.74, 0.9], "Lockdown strength c", C),
            ("thr", dfs["thr"], [50, 100, 200], "Close threshold", THR_PER_100K),
            ("r0", dfs["r0"], [2.2, 2.7, 3.6], "R$_0$", R0)]
    style = {3: dict(color="#8fb0d4", marker="s", label="Wait 3 days"),
             7: dict(color="#2a6aa0", marker="o", label="Wait 7 days")}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for j, (_, df, keep, title, base) in enumerate(cols):
        for i, (m, ylab) in enumerate([("lockdowns", "Lockdowns"), ("infected", "Infected (%)")]):
            ax = axes[i, j]
            for X in (3, 7):
                d = df[(df.X == X) & (df.value.isin(keep))]
                ax.errorbar(d.value, d[m], yerr=[d[m] - d[m + "_lo"], d[m + "_hi"] - d[m]],
                            capsize=2, **style[X])
            ax.axvline(base, ls=":", c="gray")
            ax.set_yscale("log"); ax.set_xticks(keep); ax.set_xticklabels(keep)
            if i == 0: ax.set_title(title)
            if j == 0: ax.set_ylabel(ylab)
    axes[0, 2].legend()
    plt.tight_layout(); plt.savefig(OUT / "simple_robustness.png", dpi=150); plt.close()


# ---------------- run the three scans ----------------
df_c   = scan("c", C_VALUES, "c");            df_c.to_csv(OUT / "scan_c.csv", index=False)
df_r0  = scan("R0", R0_VALUES, "r0");         df_r0.to_csv(OUT / "scan_r0.csv", index=False)
df_thr = scan("threshold", THR_VALUES, "thr"); df_thr.to_csv(OUT / "scan_threshold.csv", index=False)

plot_scan(df_c,   "lockdown strength c",                              C,            "Effect of lockdown strength", "scan_c.png")
plot_scan(df_r0,  "R0",                                               R0,           "Effect of R0",                "scan_r0.png")
plot_scan(df_thr, "closing threshold (cases per 100,000 per week)",   THR_PER_100K, "Effect of closing threshold", "scan_threshold.png")
plot_slide({"c": df_c, "r0": df_r0, "thr": df_thr})
