"""
05_r_rule_vs_wait.py - R RULE vs WAIT RULE (slide: "Can the estimated R be used as a signal to open?")

Wait rule : open after X days in a row with no new case.
R rule    : open when the estimated R (Cori method, 7-day window) has been below 1 for 7 days in a row
            (a toy rule made by us; R < 1 as the target of a lockdown is discussed by Yung et al. 2020).
The R estimate is computed inside the simulation every day, with the same formula as epyestim.

Output (in results/): r_rule.png (boxplots: 25-75%, line = median) and r_rule_summary.csv.
The dashed gray line is the reference case without any lockdown.
Run: python 05_r_rule_vs_wait.py
"""
import pandas as pd
import matplotlib.pyplot as plt

from lockdown_model import OUT, WAIT, R_RULE, NO_LOCKDOWN, run_many

settings = [("wait X=1", WAIT, 1), ("wait X=3", WAIT, 3), ("wait X=7", WAIT, 7),
            ("wait X=14", WAIT, 14), ("R rule", R_RULE, 1)]
res = {name: run_many(rule, wait) for name, rule, wait in settings}
ref = run_many(NO_LOCKDOWN).infected_pct.median()        # share infected without any lockdown

# ---- summary table
summary = pd.DataFrame({name: {"lockdowns (median)": d.lockdowns.median(),
                               "runs with exactly 1 lockdown (%)": 100 * (d.lockdowns == 1).mean(),
                               "lockdown days (median)": d.lockdown_days.median(),
                               "infected % (median)": d.infected_pct.median()}
                        for name, d in res.items()}).T.round(1)
print(summary.to_string())
print(f"no lockdown: {ref:.1f}% infected (median)")
summary.to_csv(OUT / "r_rule_summary.csv")

# ---- figure: one box per rule, log scale
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
panels = [("lockdowns", "Number of lockdowns"), ("lockdown_days", "Days in lockdown (total)"),
          ("infected_pct", "Share of Bern infected (%)")]
for a, (col, lab) in zip(ax, panels):
    a.boxplot([res[n][col] for n in res], showfliers=False)
    a.set_xticks(range(1, len(res) + 1)); a.set_xticklabels(list(res), rotation=35, ha="right")
    a.set_yscale("log"); a.set_title(lab)
    if col == "infected_pct":                            # reference: no lockdown
        a.axhline(ref, ls="--", c="gray")
        a.text(0.6, ref * 1.05, f"no lockdown ({ref:.0f}%)", fontsize=8, color="gray")
fig.suptitle("Wait rule vs R rule (box = 25-75%, line = median)")
plt.tight_layout(); plt.savefig(OUT / "r_rule.png", dpi=150); plt.close()
