# Lockdown project: how many lockdowns does it take to end an epidemic?

Stochastic SEIR model (Gillespie algorithm) of a SARS-like virus in Bern (N = 139,624) with an
adaptive lockdown: close at 100 cases per 100,000 per week, open again after X days with no new case.
Course: Computational Epidemiology 2026.

## Files

| File | What it does | Slide figure |
|---|---|---|
| `lockdown_model.py` | Shared model: parameters, Gillespie simulation, opening rules, helper functions | - |
| `01_main_experiment.py` | Wait rule for X = 1 to 10, 14, 20, plus the no-lockdown reference | Main figure |
| `02_example_runs.py` | One example run: no lockdown, X = 1, X = 7 | Example simulation |
| `03_parameter_scans.py` | One-at-a-time scans of c, R0 and closing threshold | Robustness figure |
| `04_r_estimation_lag.py` | True R vs R estimated from cases (epyestim) and its delay | Left plot, R rule slide |
| `05_r_rule_vs_wait.py` | Wait rule vs "R < 1 for 7 days" rule | Right plots, R rule slide |
| `06_sanity_checks.py` | Final size vs ODE and final-size equation; early extinction vs 1/R0 | Checks |

All figures and tables are written to `results/`.

## How to run

```
pip install -r requirements.txt
python 01_main_experiment.py        # about 1 min
python 02_example_runs.py
python 03_parameter_scans.py        # about 1 to 3 min
python 04_r_estimation_lag.py
python 05_r_rule_vs_wait.py
python 06_sanity_checks.py
```

For a quick test with fewer simulations: `LOCKDOWN_RUNS=20 python 03_parameter_scans.py`
(the default is 200 runs per setting). Simulations use fixed seeds (0, 1, 2, ...), so results are reproducible.
`numba` only makes the simulation loop fast; the logic is plain Python.

## Rules in the model

- **Close:** weekly cases >= 139.6 on 3 days in a row, then close 2 days later (German Bundesnotbremse 2021).
- **Wait rule (main):** open after X days in a row with no new case.
- **R rule (extension, toy rule):** open when the estimated R (Cori et al. 2013) was below 1 for 7 days in a row.

## Parameters and sources

R0 = 2.7 (Riley et al. 2003), latent period 6.4 days (Donnelly et al. 2003), serial interval 8.4 days
(Lipsitch et al. 2003), so the infectious period is 8.4 - 6.4 = 2 days, lockdown strength c = 0.74 (Jarvis et al. 2020).

The code was written with help from Claude (an AI assistant) and checked with the sanity checks.
