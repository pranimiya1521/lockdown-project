"""
lockdown_model.py - shared core of the lockdown project.

Every script in this repo imports from here, so the model exists in ONE place only.

What the model does
-------------------
A stochastic SEIR model for a SARS-like virus in Bern (N = 139,624), simulated with
the Gillespie algorithm. The city is either OPEN or CLOSED (lockdown):
  * OPEN   -> contacts are normal (infection rate beta0)
  * CLOSED -> contacts are reduced by a factor c (infection rate beta0 * (1 - c))

Closing rule (checked once at the end of every day):
  weekly cases >= threshold on ON_DAYS days in a row  ->  close DELAY days later.
Opening rule (checked once at the end of every day while closed), one of:
  WAIT         : open after `wait` days in a row with no new case
  R_RULE       : open when the estimated R (Cori method) was below 1 for R_DAYS days in a row
  NO_LOCKDOWN  : never close (this is the reference case)

A "case" is a person moving from E (exposed) to I (infectious).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import gamma as gamma_dist

# ---------------------------------------------------------------- parameters
# Sources are listed in the report (Riley 2003, Donnelly 2003, Lipsitch 2003, Jarvis 2020).
N = 139_624                                  # population of Bern
R0, LATENT, INFECTIOUS, C = 2.7, 6.4, 2.0, 0.74
GAMMA, SIGMA = 1 / INFECTIOUS, 1 / LATENT    # rates = 1 / duration (recovery, becoming sick)
BETA0 = R0 * GAMMA                           # infection rate without lockdown: 1.35 per day
THR_PER_100K = 100                           # closing threshold: cases per 100,000 per week
THRESHOLD = THR_PER_100K / 100_000 * N       # = 139.6 cases per week in Bern (the report rounds to 140)
ON_DAYS, DELAY = 3, 2                        # threshold must hold 3 days in a row, then 2 days delay
MIN_OUTBREAK = 20                            # runs with fewer infections died out by chance: dropped
T_MAX = 20_000                               # safety limit on simulated days

# Number of simulations per setting. Set the environment variable LOCKDOWN_RUNS=20
# for a quick test run (e.g. `LOCKDOWN_RUNS=20 python 03_parameter_scans.py`).
RUNS = int(os.environ.get("LOCKDOWN_RUNS", 200))

# Settings of the R estimator (Cori et al. 2013) used by the R rule
SI_MEAN, SI_SD = 8.4, 3.8                    # serial interval, Lipsitch et al. 2003
WINDOW = 7                                   # days pooled by the estimator
R_DAYS = 7                                   # R must stay below 1 for this many days (toy value)

# Opening rules (integer codes so numba can use them)
WAIT, R_RULE, NO_LOCKDOWN = 0, 1, 2

# All figures and tables are written here
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# Serial-interval weights: W[0] = probability of a 1-day lag, W[1] = 2-day lag, ...
# (gamma distribution discretised to whole days and normalised to sum to 1)
_k = np.arange(0, 41)
_w = np.diff(gamma_dist.cdf(_k, (SI_MEAN / SI_SD) ** 2, scale=SI_SD ** 2 / SI_MEAN))
W = _w / _w.sum()


@njit(cache=True)
def r_hat(cases, day, w, window):
    """Cori posterior mean of R at the end of `day` (Gamma prior a = 1, b = 5).

    R is roughly (cases in the last `window` days) / (infectious pressure from earlier cases,
    weighted by the serial interval w). Same formula as EpiEstim / epyestim.
    """
    inc = 0.0   # new cases inside the window
    lam = 0.0   # total infectious pressure inside the window
    for d in range(max(0, day - window + 1), day + 1):
        inc += cases[d]
        for s in range(1, len(w) + 1):
            if d - s >= 0:
                lam += cases[d - s] * w[s - 1]
    return (1.0 + inc) / (1.0 / 5.0 + lam)


@njit(cache=True)
def simulate(seed, rule, wait, beta0, c, threshold, w, record):
    """One Gillespie run.

    rule   : WAIT, R_RULE or NO_LOCKDOWN (how the lockdown is lifted / whether it exists)
    wait   : X, days with no new case before opening (only used by WAIT)
    record : if True, also store the lockdown flag and S for every day (needed for plots)

    Returns: infected_total, n_lockdowns, lockdown_days, daily_cases, locked_per_day, S_per_day
    """
    np.random.seed(seed)
    S, E, I = N - 1, 0, 1                        # start with one infectious person
    cases = np.zeros(T_MAX)
    locked_day = np.zeros(T_MAX if record else 1, np.bool_)
    S_day = np.zeros(T_MAX if record else 1)
    t, day = 0.0, 0
    locked = False
    days_no_case = 0                             # counter for the wait rule
    days_r_low = 0                               # counter for the R rule
    streak = 0                                   # days in a row above the closing threshold
    close_at = -1                                # day on which the lockdown will start (-1 = none planned)
    n_lock = 0; lock_days = 0; infected = 1

    while day < T_MAX:
        # --- the three event rates (infection is reduced during lockdown)
        beta = beta0 * (1.0 - c) if locked else beta0
        a_inf = beta * S * I / N                 # S -> E
        a_lat = SIGMA * E                        # E -> I  (a new "case")
        a_rec = GAMMA * I                        # I -> R
        a_tot = a_inf + a_lat + a_rec
        if a_tot == 0.0:
            break                                # E + I = 0: the epidemic is over

        # --- Gillespie step 1: when is the next event?
        t_next = t + np.random.exponential(1.0 / a_tot)

        if t_next >= day + 1:
            # The next event is after the end of today: stop at the day boundary, apply the
            # rules, then draw again (allowed because exponential waiting times have no memory).
            if record:
                locked_day[day] = locked
                S_day[day] = S
            if locked:
                lock_days += 1
                if rule == WAIT:
                    # count days in a row with no new case; one case resets the counter
                    if cases[day] == 0: days_no_case += 1
                    else: days_no_case = 0
                    if days_no_case >= wait:
                        locked = False; streak = 0; close_at = -1
                else:
                    # R rule: count days in a row with estimated R below 1
                    if r_hat(cases, day, w, WINDOW) < 1.0: days_r_low += 1
                    else: days_r_low = 0
                    if days_r_low >= R_DAYS:
                        locked = False; streak = 0; close_at = -1
            else:
                # city is open: count cases in the last 7 days and check the closing threshold
                week = 0.0
                for k in range(max(0, day - 6), day + 1):
                    week += cases[k]
                streak = streak + 1 if week >= threshold else 0
                if streak >= ON_DAYS and close_at < 0 and rule != NO_LOCKDOWN:
                    close_at = day + DELAY
            # the planned lockdown starts when its day has come
            if (not locked) and close_at >= 0 and day >= close_at:
                locked = True; n_lock += 1
                days_no_case = 0; days_r_low = 0; close_at = -1; streak = 0
            day += 1; t = float(day)
            continue

        # --- Gillespie step 2: which event happens? (probability proportional to its rate)
        t = t_next
        u = np.random.random() * a_tot
        if u < a_inf:
            S -= 1; E += 1; infected += 1
        elif u < a_inf + a_lat:
            E -= 1; I += 1; cases[day] += 1      # becoming sick = a new case today
        else:
            I -= 1                               # recovery

    return infected, n_lock, lock_days, cases[:day], locked_day[:day], S_day[:day]


def run_many(rule=WAIT, wait=1, r0=R0, c=C, thr=THR_PER_100K, runs=None):
    """Run seeds 0, 1, 2, ... until `runs` runs took off (>= MIN_OUTBREAK infections).

    Runs that die out by chance are dropped and replaced; their share is stored in
    df.attrs["extinct_share"] (it should be close to 1 / R0, a sanity check).
    Returns one row per run: seed, infected_pct, lockdowns, lockdown_days.
    """
    runs = RUNS if runs is None else runs
    beta0 = r0 * GAMMA                           # beta = R0 * gamma
    threshold = thr / 100_000 * N
    rows, seed = [], 0
    while len(rows) < runs:
        inf, nl, ld, _, _, _ = simulate(seed, rule, wait, beta0, c, threshold, W, False)
        if inf >= MIN_OUTBREAK:
            rows.append((seed, inf / N * 100, nl, ld))
        seed += 1
    df = pd.DataFrame(rows, columns=["seed", "infected_pct", "lockdowns", "lockdown_days"])
    df.attrs["extinct_share"] = 1 - len(rows) / seed
    return df


def get_run(rule=WAIT, wait=1, seed0=0):
    """First run (from seed0 on) that takes off and, unless NO_LOCKDOWN, has a lockdown.

    Returns a dict with the daily traces, used for the example plots.
    """
    seed = seed0
    while True:
        inf, nl, ld, cases, locked, S = simulate(seed, rule, wait, BETA0, C, THRESHOLD, W, True)
        if inf >= MIN_OUTBREAK and (nl > 0 or rule == NO_LOCKDOWN):
            return dict(seed=seed, infected_pct=inf / N * 100, n_lock=nl,
                        cases=cases, locked=locked, S=S)
        seed += 1
