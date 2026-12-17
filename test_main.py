"""Quick sanity checks for the simulation. Run: python test_main.py"""
import numpy as np
import main as m

data = m.load_dataset()
total = data["demand"].sum()

# 1. No equipment -> nothing is served.
r = m.simulate([[0, 0, 0]], data)
assert abs(r["unserved"][0] - total) < 1e-6 and r["service"][0] == 0 and r["yearly_cost"][0] == 0

# 2. Huge system -> everything is served.
assert m.simulate([[20000, 500, 5000]], data)["service"][0] > 0.9999

# 3. Battery charge always stays between empty and full.
r = m.simulate([[800, 5, 60]], data, keep_history=True)
assert r["soc"].min() >= -1e-6 and r["soc"].max() <= 60 * m.BATTERY_KWH + 1e-6

# 4. Energy is conserved: production + battery drawdown = served + lost surplus + battery losses.
served = total - r["unserved_hourly"].sum()
battery_drawdown = 60 * m.BATTERY_KWH * 0.5 - r["soc"][-1, 0]
losses = r["production"].sum() + battery_drawdown - served - r["curtailed"][0]
assert 0 <= losses < 0.15 * r["production"].sum(), losses

# 5. Mutation and crossover never leave the allowed range.
rng = np.random.default_rng(0)
kids = m.mutate(m.crossover(m.random_population(1000, rng), m.random_population(1000, rng), rng), rng)
assert (kids >= 0).all() and (kids <= m.MAX_GENES).all()

print("All 5 checks passed.")
