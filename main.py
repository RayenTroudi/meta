"""GreenEnergy Optimizer v2.
Finds how many solar panels, wind turbines and batteries a village needs for a
full year (8760 hours) at the lowest yearly cost, using a genetic algorithm.
Run: python main.py   (charts are saved in the results/ folder)"""
import csv
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA_FILE = HERE / "energy_dataset.csv"
RESULTS = HERE / "results"

# ---------------------------------------------------------------- economics
# Indicative installed prices (US $). Replace with local quotes for a real study.
DISCOUNT_RATE = 0.06
EQUIPMENT = {             # price, lifetime (years), yearly maintenance (% of price)
    "solar":   (300,   25, 0.01),   # one 400 W panel
    "wind":    (30000, 20, 0.03),   # one 10 kW turbine
    "battery": (4000,  12, 0.02),   # one 10 kWh lithium battery
}

def yearly_cost(price, life, maintenance):
    """Spread the purchase price over the lifetime (capital recovery factor) + maintenance."""
    crf = DISCOUNT_RATE / (1 - (1 + DISCOUNT_RATE) ** -life)
    return price * (crf + maintenance)

YEARLY_COST = np.array([yearly_cost(*EQUIPMENT[k]) for k in ("solar", "wind", "battery")])
PRICE = np.array([EQUIPMENT[k][0] for k in ("solar", "wind", "battery")])

# ---------------------------------------------------------------- technical
BATTERY_KWH = 10.0
BATTERY_POWER_KW = 5.0      # max charge/discharge per battery per hour
EFFICIENCY = 0.95           # each way -> about 90 % round trip
MIN_SERVICE_LEVEL = 0.99    # at least 99 % of the yearly demand must be served
UNSERVED_COST = 1.0         # $/kWh: cost of a backup (diesel) when renewables fall short
PENALTY = 100.0             # $/kWh missing below the 99 % target

# ---------------------------------------------------------------- genetic algorithm
MAX_GENES = np.array([1500, 40, 400])   # max panels, turbines, batteries
POPULATION_SIZE = 60
GENERATIONS = 100
MUTATION_RATE = 0.20
ELITE_COUNT = 2
RANDOM_SEED = 42


def load_dataset():
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("The dataset is empty.")
    col = lambda name, kind=float: np.array([kind(r[name]) for r in rows])
    return {"month": col("month", int), "demand": col("demand_kwh"),
            "solar": col("solar_per_panel_kwh"), "wind": col("wind_per_turbine_kwh")}


def simulate(population, data, keep_history=False):
    """Simulate every solution of the population hour by hour, all at once.
    population: array of shape (n, 3) = [panels, turbines, batteries]."""
    pop = np.asarray(population, dtype=float)
    capacity = pop[:, 2] * BATTERY_KWH
    power = pop[:, 2] * BATTERY_POWER_KW
    soc = start_soc = capacity * 0.5                     # batteries start half full
    production = np.outer(data["solar"], pop[:, 0]) + np.outer(data["wind"], pop[:, 1])
    balance = production - data["demand"][:, None]        # shape (8760, n)
    unserved_h = np.zeros_like(balance)
    curtailed = np.zeros(len(pop))
    history = np.zeros_like(balance) if keep_history else None

    for t in range(len(balance)):
        surplus = np.maximum(balance[t], 0)
        shortage = np.maximum(-balance[t], 0)
        charge = np.minimum(np.minimum(surplus, power), (capacity - soc) / EFFICIENCY)
        discharge = np.minimum(np.minimum(shortage, power), soc * EFFICIENCY)
        soc = soc + charge * EFFICIENCY - discharge / EFFICIENCY
        curtailed += surplus - charge
        unserved_h[t] = shortage - discharge
        if keep_history:
            history[t] = soc

    # Energy borrowed from the initial battery charge must be paid back.
    unserved = unserved_h.sum(axis=0) + np.maximum(start_soc - soc, 0)
    total_demand = data["demand"].sum()
    service = 1 - unserved / total_demand
    cost = pop @ YEARLY_COST
    fitness = (cost + UNSERVED_COST * unserved
               + PENALTY * np.maximum(MIN_SERVICE_LEVEL - service, 0) * total_demand)
    result = {"fitness": fitness, "yearly_cost": cost, "investment": pop @ PRICE,
              "service": service, "unserved": unserved, "curtailed": curtailed,
              "shortage_hours": (unserved_h > 1e-6).sum(axis=0),
              "solar_kwh": data["solar"].sum() * pop[:, 0], "wind_kwh": data["wind"].sum() * pop[:, 1],
              "cost_per_kwh": cost / np.maximum(total_demand - unserved, 1)}
    if keep_history:
        result.update(soc=history, unserved_hourly=unserved_h, production=production)
    return result


def random_population(n, rng):
    return rng.integers(0, MAX_GENES + 1, size=(n, 3))


def tournament(fitness, n, rng, k=3):
    """Pick n parents: each time take k random solutions and keep the best one."""
    contenders = rng.integers(0, len(fitness), size=(n, k))
    return contenders[np.arange(n), fitness[contenders].argmin(axis=1)]


def crossover(parent1, parent2, rng):
    """One-point crossover: genes before the cut come from parent1, after from parent2."""
    cut = rng.integers(1, 3, size=len(parent1))
    return np.where(np.arange(3) < cut[:, None], parent1, parent2)


def mutate(children, rng):
    """Each gene has a 20 % chance to change: usually a small step (+-5 % of its range),
    sometimes (1 time in 5) a completely new random value to explore further."""
    mutate_mask = rng.random(children.shape) < MUTATION_RATE
    big_jump = rng.random(children.shape) < 0.2
    small_step = np.rint(children + rng.normal(0, 0.05 * MAX_GENES, children.shape))
    new = np.where(big_jump, random_population(len(children), rng), small_step)
    return np.clip(np.where(mutate_mask, new, children), 0, MAX_GENES).astype(int)


def genetic_algorithm(data, rng):
    population = random_population(POPULATION_SIZE, rng)
    best_history = []
    for _ in range(GENERATIONS):
        fitness = simulate(population, data)["fitness"]
        order = np.argsort(fitness)
        best_history.append(fitness[order[0]])
        elite = population[order[:ELITE_COUNT]]
        n = POPULATION_SIZE - ELITE_COUNT
        p1 = population[tournament(fitness, n, rng)]
        p2 = population[tournament(fitness, n, rng)]
        population = np.vstack([elite, mutate(crossover(p1, p2, rng), rng)])
    fitness = simulate(population, data)["fitness"]
    return population[fitness.argmin()], np.array(best_history)


def random_search(data, rng, evaluations):
    """Baseline: test the same number of purely random solutions."""
    fitness = np.concatenate([simulate(random_population(500, rng), data)["fitness"]
                              for _ in range(evaluations // 500)])
    return np.minimum.accumulate(fitness)


def save_charts(best, ga_history, random_history, data):
    RESULTS.mkdir(exist_ok=True)
    r = simulate([best], data, keep_history=True)

    # 1. Convergence: genetic algorithm vs random search, same number of tests
    plt.figure(figsize=(8, 4.5))
    plt.plot(np.arange(1, len(ga_history) + 1) * POPULATION_SIZE, ga_history, label="Genetic algorithm", lw=2)
    plt.plot(np.arange(1, len(random_history) + 1), random_history, label="Random search", lw=2, ls="--")
    plt.yscale("log")
    plt.xlabel("Solutions tested")
    plt.ylabel("Best fitness ($/year, log scale)")
    plt.title("Convergence: genetic algorithm vs random search")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "convergence.png", dpi=150)
    plt.close()

    # 2. Monthly energy: solar + wind production vs demand
    months = np.arange(1, 13)
    by_month = lambda values: np.array([values[data["month"] == m].sum() for m in months]) / 1000
    solar_m = by_month(data["solar"] * best[0])
    wind_m = by_month(data["wind"] * best[1])
    plt.figure(figsize=(9, 4.5))
    plt.bar(months, solar_m, label="Solar", color="#f2b705")
    plt.bar(months, wind_m, bottom=solar_m, label="Wind", color="#3a86ff")
    plt.plot(months, by_month(data["demand"]), "k-o", label="Demand", lw=2)
    plt.bar(months, by_month(r["unserved_hourly"][:, 0]), color="#e63946", label="Unserved")
    plt.xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    plt.ylabel("Energy (MWh)")
    plt.title("Monthly production of the best solution vs demand")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "monthly_energy.png", dpi=150)
    plt.close()

    # 3. Two weeks hour by hour: a sunny summer week and the hardest week of the year
    daily_production = r["production"][:, 0].reshape(-1, 24).sum(axis=1)
    hardest = 24 * int(np.convolve(daily_production, np.ones(7), "valid").argmin())  # starts at midnight
    capacity = best[2] * BATTERY_KWH
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharey=True)
    for ax, start, title in [(axes[0], 24 * 172, "Summer week (late June)"),
                             (axes[1], hardest, f"Hardest week (least wind and sun, day {hardest // 24 + 1})")]:
        h = slice(start, start + 168)
        x = np.arange(168)
        ax.stackplot(x, data["solar"][h] * best[0], data["wind"][h] * best[1],
                     labels=["Solar", "Wind"], colors=["#f2b705", "#3a86ff"], alpha=0.8)
        ax.plot(x, data["demand"][h], "k", lw=1.5, label="Demand")
        ax.set_title(title)
        ax.set_ylabel("kWh per hour")
        soc_ax = ax.twinx()
        soc_ax.plot(x, 100 * r["soc"][h, 0] / max(capacity, 1), color="#2a9d8f", lw=2, label="Battery %")
        soc_ax.set_ylim(0, 105)
        soc_ax.set_ylabel("Battery charge (%)")
        ax.legend(loc="upper left", fontsize=8)
        soc_ax.legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.set_xticks(np.arange(0, 169, 24), [f"Day {i + 1}" for i in range(7)] + [""])
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "weeks.png", dpi=150)
    plt.close(fig)


def main():
    data = load_dataset()
    rng = np.random.default_rng(RANDOM_SEED)
    evaluations = POPULATION_SIZE * GENERATIONS

    t0 = time.perf_counter()
    best, ga_history = genetic_algorithm(data, rng)
    ga_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    random_history = random_search(data, rng, evaluations)
    seconds_per_test = (time.perf_counter() - t0) / evaluations

    r = {k: v[0] for k, v in simulate([best], data).items()}
    solar, wind, batteries = best
    search_space = int(np.prod(MAX_GENES + 1))
    total_demand = data["demand"].sum()

    print("\n" + "=" * 64)
    print("        GREENENERGY OPTIMIZER v2 - ONE YEAR, 8760 HOURS")
    print("=" * 64)
    print(f"Solar panels (400 W)        : {solar}")
    print(f"Wind turbines (10 kW)       : {wind}")
    print(f"Batteries (10 kWh)          : {batteries}  ({batteries * BATTERY_KWH:,.0f} kWh storage)")
    print("-" * 64)
    print(f"Investment                  : ${r['investment']:,.0f}")
    print(f"Yearly cost (equipment)     : ${r['yearly_cost']:,.0f} / year")
    print(f"Cost of energy              : ${r['cost_per_kwh']:.3f} / kWh")
    print("-" * 64)
    print(f"Yearly demand               : {total_demand:,.0f} kWh")
    print(f"Service level               : {r['service']:.2%}  (target {MIN_SERVICE_LEVEL:.0%})")
    print(f"Unserved energy             : {r['unserved']:,.0f} kWh/year in {r['shortage_hours']} hours")
    print(f"Solar production            : {r['solar_kwh']:,.0f} kWh "
          f"({r['solar_kwh'] / (r['solar_kwh'] + r['wind_kwh']):.0%})")
    print(f"Wind production             : {r['wind_kwh']:,.0f} kWh "
          f"({r['wind_kwh'] / (r['solar_kwh'] + r['wind_kwh']):.0%})")
    print(f"Surplus energy lost         : {r['curtailed']:,.0f} kWh "
          f"({r['curtailed'] / (r['solar_kwh'] + r['wind_kwh']):.0%} of production)")
    print("-" * 64)
    print(f"Genetic algorithm best      : ${ga_history[-1]:,.0f}  ({evaluations:,} tests, {ga_seconds:.1f} s)")
    print(f"Random search best          : ${random_history[-1]:,.0f}  (same {evaluations:,} tests)")
    print(f"Testing every combination   : {search_space:,} solutions, about "
          f"{search_space * seconds_per_test / 3600:,.0f} hours")
    print("Best fitness by generation:")
    for g in [0, 4, 9, 19, 49, GENERATIONS - 1]:
        print(f"  Generation {g + 1:3d}: ${ga_history[g]:,.0f}")
    print("=" * 64)
    print("Target reached." if r["service"] >= MIN_SERVICE_LEVEL else "Warning: target NOT reached.")

    save_charts(best, ga_history, random_history, data)
    print(f"Charts saved in {RESULTS.name}/: convergence.png, monthly_energy.png, weeks.png")


if __name__ == "__main__":
    main()
