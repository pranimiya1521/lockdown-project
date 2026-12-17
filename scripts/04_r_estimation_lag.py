"""
04_r_estimation_lag.py - TRUE R vs ESTIMATED R (slide: "Can the estimated R be used as a signal to open?")

Question: if we only see the daily cases (as in real life), how late does the estimated R
show that a lockdown works?
  * true R      : computed from the model (R0 * (1 - c * lockdown) * S / N). Only a simulation knows it.
  * estimated R : Cori et al. (2013) method (EpiEstim) on the daily cases, 7-day window.

Output: results/epyestim_example.png (one example run) and a printed table:
days from the start of the lockdown until the estimate is below 1 (mean) and clearly below 1
(upper end of the 95% interval below 1), over 100 runs.
Needs: pip install epyestim
Run: python 04_r_estimation_lag.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gamma as gamma_dist
import epyestim
from epyestim.distributions import discretise_gamma

from lockdown_model import OUT, N, R0, C, SI_MEAN, SI_SD, WINDOW, WAIT, get_run

X = 7                                      # wait rule used to end the lockdown in these runs

# serial interval for the estimator (gamma with mean 8.4 and SD 3.8 days, Lipsitch et al. 2003)
si = discretise_gamma(a=(SI_MEAN / SI_SD) ** 2, scale=SI_SD ** 2 / SI_MEAN)
si[0] = 0.0                                # a case cannot infect someone on the same day
si = si / si.sum()


def estimate(cases):
    """Cori estimate of R(t): posterior mean and 95% interval, indexed by day."""
    post = epyestim.estimate_r.estimate_r(pd.Series(cases.astype(float)), si,
                                          a_prior=1, b_prior=5, window_size=WINDOW)
    a, b = post.a_posterior, post.b_posterior      # R(t) ~ Gamma(shape a, scale b)
    return pd.DataFrame({"mean": a * b,
                         "low": gamma_dist.ppf(0.025, a, scale=b),
                         "high": gamma_dist.ppf(0.975, a, scale=b)})


def delays(locked, est):
    """Days from the first lockdown day until the estimate is below 1 (mean), and clearly below 1."""
    start = int(np.argmax(locked))
    after = est[est.index >= start]
    d_mean = after.index[after["mean"] < 1]
    d_high = after.index[after["high"] < 1]
    return start, (d_mean[0] - start if len(d_mean) else np.nan), (d_high[0] - start if len(d_high) else np.nan)


# ---------------- 1) one example run: true R vs estimated R ----------------
run = get_run(WAIT, X)
cases, locked = run["cases"], run["locked"]
est = estimate(cases)
R_true = R0 * (1 - C * locked) * run["S"] / N      # drops to 0.7 in lockdown, falls slowly with immunity
start, d_mean, d_high = delays(locked, est)

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].bar(range(len(cases)), cases, color="firebrick", width=1.0)
ax[0].fill_between(range(len(locked)), 0, cases.max(), where=locked, color="steelblue", alpha=0.2, label="lockdown")
ax[0].set_ylabel("new cases per day"); ax[0].legend()
ax[1].plot(est.index, est["mean"], label="estimated R (epyestim)", color="black")
ax[1].fill_between(est.index, est["low"], est["high"], color="black", alpha=0.15, label="95% interval")
ax[1].plot(R_true, color="red", label="true R (from the model)")
ax[1].axhline(1, ls=":", c="gray"); ax[1].set_ylim(0, 4)
ax[1].axvline(start, ls="--", c="steelblue")       # first day of the lockdown
ax[1].set_xlabel("day"); ax[1].set_ylabel("R"); ax[1].legend()
fig.suptitle(f"Wait rule X = {X}: lockdown starts day {start}; estimate below 1 after {d_mean} days "
             f"(clearly below 1 after {d_high} days)")
plt.tight_layout(); plt.savefig(OUT / "epyestim_example.png", dpi=150); plt.close()
print(f"Example run: lockdown days = {int(locked.sum())}, starts day {start}")

# ---------------- 2) many runs: how late is the estimate? ----------------
rows, seed = [], 0
while len(rows) < 100:
    r = get_run(WAIT, X, seed)
    rows.append(delays(r["locked"], estimate(r["cases"]))[1:])
    seed = r["seed"] + 1                           # next run starts after the one we just used
dl = pd.DataFrame(rows, columns=["days_until_mean_below_1", "days_until_upper_95_below_1"])
print(dl.describe().loc[["count", "25%", "50%", "75%"]].round(1))
dl.to_csv(OUT / "estimate_delay.csv", index=False)
