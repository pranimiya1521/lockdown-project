"""
06_sanity_checks.py - SANITY CHECKS (slide: "Our model gives the same result as the ODE and as 1/R0")

Check 1 - final size without lockdown: the average share infected of the stochastic model should
          match (a) a deterministic SEIR ODE and (b) the final-size equation z = 1 - exp(-R0 * z).
Check 2 - early extinction: with one starting case, the chance that the epidemic dies out early
          should be about 1 / R0 (tutorial T2).

Output: printed table and results/sanity_checks.csv.
Run: python 06_sanity_checks.py
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from lockdown_model import OUT, N, R0, GAMMA, SIGMA, NO_LOCKDOWN, run_many


def ode_final_size(r0, t_end=1000):
    """Deterministic SEIR model (no lockdown), starting with one infectious person."""
    beta = r0 * GAMMA
    def rhs(t, y):
        S, E, I, R = y
        return [-beta * S * I / N, beta * S * I / N - SIGMA * E, SIGMA * E - GAMMA * I, GAMMA * I]
    sol = solve_ivp(rhs, [0, t_end], [N - 1, 0, 1, 0], rtol=1e-8, atol=1e-8)
    return 100 * (1 - sol.y[0, -1] / N)                 # % of the population that was ever infected


def final_size_equation(r0):
    """Solve z = 1 - exp(-R0 * z) for the final share z (z = 0 is the trivial solution, so start above it)."""
    return 100 * brentq(lambda z: z - 1 + np.exp(-r0 * z), 1e-6, 1.0)


# ---- Check 1: final size at the baseline R0 (average over runs that took off)
sim = run_many(NO_LOCKDOWN, r0=R0)
rows = [{"check": f"final size, R0 = {R0}",
         "stochastic model": round(sim.infected_pct.mean(), 1),
         "ODE": round(ode_final_size(R0), 1),
         "final-size equation": round(final_size_equation(R0), 1)}]

# ---- Check 2: early extinction for several R0 (share of runs with < 20 infections vs 1 / R0)
for r0 in (1.5, 2.0, R0):
    d = run_many(NO_LOCKDOWN, r0=r0, runs=500)
    rows.append({"check": f"early extinction, R0 = {r0}",
                 "stochastic model": round(100 * d.attrs["extinct_share"], 1),
                 "ODE": np.nan, "final-size equation": np.nan,
                 "1/R0": round(100 / r0, 1)})

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(OUT / "sanity_checks.csv", index=False)
