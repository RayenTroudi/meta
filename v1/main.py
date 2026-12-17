from __future__ import annotations
import csv
import random
from pathlib import Path

DATA_FILE = Path(__file__).with_name("energy_dataset.csv")

# Parametres economiques et techniques (valeurs pedagogiques)
COST_SOLAR = 350       # cout par panneau (unite monetaire fictive)
COST_WIND = 1400       # cout par eolienne
COST_BATTERY = 600     # cout par batterie
BATTERY_CAPACITY = 4.0 # kWh par batterie
CHARGE_EFFICIENCY = 0.90
DISCHARGE_EFFICIENCY = 0.90
MAX_SOLAR = 30
MAX_WIND = 8
MAX_BATTERIES = 12
MIN_SERVICE_LEVEL = 0.98
UNSERVED_PENALTY = 5000
POPULATION_SIZE = 70
GENERATIONS = 140
MUTATION_RATE = 0.12
ELITE_COUNT = 3
RANDOM_SEED = 42


def load_dataset():
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    if not data:
        raise ValueError("Le dataset est vide.")
    return [{
        "hour": int(r["hour"]),
        "demand": float(r["demand_kwh"]),
        "solar": float(r["solar_per_panel_kwh"]),
        "wind": float(r["wind_per_turbine_kwh"]),
    } for r in data]


def simulate(chromosome, data):
    solar_count, wind_count, battery_count = chromosome
    capacity = battery_count * BATTERY_CAPACITY
    soc = capacity * 0.50  # batterie initialement chargee a 50 %
    total_demand = total_unserved = total_generated = total_curtailed = 0.0
    hourly = []

    for item in data:
        demand = item["demand"]
        renewable = solar_count * item["solar"] + wind_count * item["wind"]
        total_demand += demand
        total_generated += renewable
        balance = renewable - demand

        if balance >= 0:
            room = max(0.0, capacity - soc)
            stored = min(balance * CHARGE_EFFICIENCY, room)
            soc += stored
            curtailed = balance - stored / CHARGE_EFFICIENCY
            unserved = 0.0
        else:
            required = -balance
            available = min(soc, required / DISCHARGE_EFFICIENCY)
            delivered = available * DISCHARGE_EFFICIENCY
            soc -= available
            unserved = max(0.0, required - delivered)
            curtailed = 0.0

        total_unserved += unserved
        total_curtailed += curtailed
        hourly.append({
            "hour": item["hour"], "demand": demand, "renewable": renewable,
            "unserved": unserved, "soc": soc
        })

    service = 1.0 - total_unserved / total_demand
    investment = (solar_count * COST_SOLAR +
                  wind_count * COST_WIND +
                  battery_count * COST_BATTERY)
    # Penalite forte si le niveau de service minimum n'est pas atteint.
    deficit = max(0.0, MIN_SERVICE_LEVEL - service)
    fitness = investment + UNSERVED_PENALTY * total_unserved + 20000 * deficit
    return {
        "fitness": fitness, "investment": investment, "service": service,
        "unserved": total_unserved, "generated": total_generated,
        "curtailed": total_curtailed, "hourly": hourly
    }


def random_individual():
    return [random.randint(0, MAX_SOLAR),
            random.randint(0, MAX_WIND),
            random.randint(0, MAX_BATTERIES)]


def tournament(population, scores, k=4):
    candidates = random.sample(range(len(population)), k)
    winner = min(candidates, key=lambda i: scores[i]["fitness"])
    return population[winner][:]


def crossover(parent1, parent2):
    point = random.randint(1, 2)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def mutate(individual):
    limits = [MAX_SOLAR, MAX_WIND, MAX_BATTERIES]
    for i, limit in enumerate(limits):
        if random.random() < MUTATION_RATE:
            individual[i] = random.randint(0, limit)
    return individual


def genetic_algorithm(data):
    random.seed(RANDOM_SEED)
    population = [random_individual() for _ in range(POPULATION_SIZE)]
    best_history = []

    for generation in range(GENERATIONS):
        scores = [simulate(ind, data) for ind in population]
        ranked = sorted(zip(population, scores), key=lambda pair: pair[1]["fitness"])
        best_history.append(ranked[0][1]["fitness"])
        new_population = [ranked[i][0][:] for i in range(ELITE_COUNT)]

        while len(new_population) < POPULATION_SIZE:
            p1 = tournament(population, scores)
            p2 = tournament(population, scores)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < POPULATION_SIZE:
                new_population.append(mutate(c2))
        population = new_population

    final_scores = [simulate(ind, data) for ind in population]
    best_index = min(range(len(population)), key=lambda i: final_scores[i]["fitness"])
    return population[best_index], final_scores[best_index], best_history


def main():
    data = load_dataset()
    best, result, history = genetic_algorithm(data)
    solar, wind, batteries = best

    print("\n" + "=" * 58)
    print("          GREENENERGY OPTIMIZER - RESULTATS")
    print("=" * 58)
    print(f"Nombre de panneaux solaires : {solar}")
    print(f"Nombre d'eoliennes          : {wind}")
    print(f"Nombre de batteries          : {batteries}")
    print("-" * 58)
    print(f"Investissement estime       : {result['investment']:,.0f} u.m.")
    print(f"Taux de satisfaction        : {result['service'] * 100:.2f} %")
    print(f"Energie non satisfaite      : {result['unserved']:.2f} kWh/jour")
    print(f"Energie renouvelable produite: {result['generated']:.2f} kWh/jour")
    print(f"Energie perdue (surplus)    : {result['curtailed']:.2f} kWh/jour")
    print("-" * 58)
    print("Evolution de la meilleure fitness:")
    for i in range(0, len(history), 20):
        print(f" Generation {i+1:3d}: {history[i]:,.2f}")
    print("=" * 58)
    if result["service"] >= MIN_SERVICE_LEVEL:
        print("Objectif atteint : niveau de service minimum respecte.")
    else:
        print("Attention : niveau de service minimum non atteint.")
    print("\nLes couts sont des valeurs pedagogiques, pas des prix du marche.")


if __name__ == "__main__":
    main()