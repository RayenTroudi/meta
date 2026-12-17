"""Generate one simulated year of hourly energy data (8760 rows) for a small
Mediterranean village (about 60 homes). Run once: python generate_dataset.py"""
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("energy_dataset.csv")
rng = np.random.default_rng(7)  # fixed seed: same dataset every time

PANEL_KW = 0.4        # one 400 W solar panel
PANEL_LOSSES = 0.85   # inverter, dust and heat losses
TURBINE_KW = 10.0     # one small 10 kW wind turbine
CUT_IN, RATED, CUT_OUT = 3.0, 12.0, 25.0  # turbine power curve (m/s)
AVG_LOAD_KW = 25.0    # average village consumption

HOURS, DAYS = 8760, 365
start = datetime(2025, 1, 1)
t = np.arange(HOURS)
day, hour = t // 24, t % 24
days = np.arange(DAYS)
season = np.cos(2 * np.pi * (day - 172) / 365)  # +1 on 21 June, -1 in late December

# --- Solar: day length and sun height change with the season, clouds change every day
day_length = 12 + 2.3 * season                     # 9.7 h in winter, 14.3 h in summer
x = (hour + 0.5 - (12 - day_length / 2)) / day_length
sun = np.where((x > 0) & (x < 1), np.sin(np.pi * x), 0.0)
p_cloudy = 0.35 - 0.20 * np.cos(2 * np.pi * (days - 172) / 365)  # more cloudy days in winter
clouds = np.where(rng.random(DAYS) < p_cloudy,
                  rng.uniform(0.15, 0.60, DAYS),   # cloudy day
                  rng.uniform(0.85, 1.00, DAYS))   # clear day
solar = PANEL_KW * PANEL_LOSSES * (0.80 + 0.20 * season) * sun * clouds[day]

# --- Wind: speed follows a slow random process (calm or windy periods last for days)
phi = 0.97
noise = rng.standard_normal(HOURS) * np.sqrt(1 - phi**2)
z = np.zeros(HOURS)
for i in range(1, HOURS):
    z[i] = phi * z[i - 1] + noise[i]
speed = (6.0 - 1.0 * season) * (1 + 0.15 * np.sin(2 * np.pi * (hour - 9) / 24)) * np.exp(0.5 * z - 0.125)
power_share = np.clip((speed**3 - CUT_IN**3) / (RATED**3 - CUT_IN**3), 0, 1)
wind = np.where(speed < CUT_OUT, TURBINE_KW * power_share, 0.0)

# --- Demand: daily profile, summer air conditioning, winter heating, weekends, noise
profile = np.array([0.55, 0.50, 0.48, 0.47, 0.50, 0.60, 0.80, 0.95, 0.95, 0.90, 0.88, 0.90,
                    0.95, 0.92, 0.88, 0.90, 1.00, 1.15, 1.35, 1.45, 1.40, 1.20, 0.95, 0.70])
profile /= profile.mean()
seasonal = 1 + 0.30 * np.maximum(season, 0) + 0.12 * np.maximum(-season, 0)
weekend = np.where((start.weekday() + day) % 7 >= 5, 1.05, 1.0)
demand = AVG_LOAD_KW * profile[hour] * seasonal * weekend * (1 + 0.05 * rng.standard_normal(HOURS))

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "month", "hour", "demand_kwh", "solar_per_panel_kwh", "wind_per_turbine_kwh"])
    for i in range(HOURS):
        ts = start + timedelta(hours=int(i))
        w.writerow([ts.strftime("%Y-%m-%d %H:%M"), ts.month, ts.hour,
                    round(demand[i], 3), round(solar[i], 4), round(wind[i], 4)])

print(f"Wrote {HOURS} rows to {OUT.name}")
print(f"Yearly demand          : {demand.sum():,.0f} kWh")
print(f"Yearly output / panel  : {solar.sum():,.0f} kWh  (capacity factor {solar.mean() / PANEL_KW:.1%})")
print(f"Yearly output / turbine: {wind.sum():,.0f} kWh  (capacity factor {wind.mean() / TURBINE_KW:.1%})")
