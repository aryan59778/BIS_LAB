import math
import numpy as np

# Set random seed for reproducible results
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Shortest Delivery Route Optimization)
# ==============================================================================
# Delivery stops on a 2D city grid (coordinates in km)
DELIVERY_STOPS = {
    "D0 (Depot)":      (5, 5),
    "C1 (North Mall)": (15, 42),
    "C2 (Tech Park)":  (42, 45),
    "C3 (East Hub)":   (48, 22),
    "C4 (Old Town)":   (25, 12),
    "C5 (Riverfront)": (8, 26),
    "C6 (University)": (32, 38),
    "C7 (Market Sq)":  (22, 28),
    "C8 (South Gate)": (38, 8),
    "C9 (Airport)":    (46, 36),
}

STOP_NAMES = list(DELIVERY_STOPS.keys())
SHORT_NAMES = [name.split()[0] for name in STOP_NAMES]
COORDS = np.array(list(DELIVERY_STOPS.values()), dtype=float)
NUM_CUSTOMERS = len(COORDS) - 1  # Exclude Depot D0 (fixed start & end)


def decode_route(nest):
    """Decodes continuous nest vector (random keys) into a delivery route."""
    customer_order = (np.argsort(nest) + 1).tolist()  # indices 1..NUM_CUSTOMERS
    return [0] + customer_order + [0]


def objective_function(nest):
    """
    Mathematical function to minimize:
      Total Euclidean distance (km) of the closed-loop delivery route.
    """
    route = decode_route(nest)
    total_distance = 0.0
    for i in range(len(route) - 1):
        p1, p2 = COORDS[route[i]], COORDS[route[i + 1]]
        total_distance += float(np.linalg.norm(p2 - p1))
    return total_distance


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
NUM_NESTS = 40          # Population size (number of host nests)
PA = 0.25               # Probability of discovery / abandoning worst nests
MAX_ITER = 300          # Number of iterations
LAMBDA = 1.5            # Lévy flight exponent (1 < lambda <= 3)
STEP_SCALE = 0.05       # Lévy step size scaling factor


# ==============================================================================
# STEP 3: INITIALIZE POPULATION
# ==============================================================================
def initialize_nests(num_nests, dim):
    """Generates initial population of nests with random continuous positions in [0, 1]."""
    return np.random.uniform(0.0, 1.0, size=(num_nests, dim))


# ==============================================================================
# STEP 4: EVALUATE FITNESS
# ==============================================================================
def evaluate_nests(nests):
    """Evaluates objective distance for every nest (lower distance = better fitness)."""
    return np.array([objective_function(nest) for nest in nests])


# ==============================================================================
# STEP 5: GENERATE NEW SOLUTIONS VIA LÉVY FLIGHTS
# ==============================================================================
def levy_flight_step(dim, beta=LAMBDA):
    """Generates a Lévy flight step vector using Mantegna's algorithm."""
    sigma_u = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma_u, size=dim)
    v = np.random.normal(0, 1.0, size=dim)
    step = u / (np.abs(v) ** (1 / beta))
    return step


def generate_new_solution(nest, best_nest):
    """Produces a new cuckoo egg via Lévy flight toward/around the best nest."""
    step = levy_flight_step(len(nest))
    new_nest = nest + STEP_SCALE * step * (nest - best_nest + np.random.normal(0, 0.2, size=len(nest)))
    return np.clip(new_nest, 0.0, 1.0)


# ==============================================================================
# STEP 6: ABANDON WORST NESTS
# ==============================================================================
def abandon_worst_nests(nests, distances, pa=PA):
    """Abandons fraction pa of the worst nests and builds new random nests."""
    num_abandon = max(1, int(pa * len(nests)))
    worst_indices = np.argsort(distances)[-num_abandon:]
    new_nests = nests.copy()
    for idx in worst_indices:
        # Replace abandoned nest with a new random solution
        new_nests[idx] = np.random.uniform(0.0, 1.0, size=nests.shape[1])
    return new_nests


# ==============================================================================
# STEP 7: ITERATE (Main Cuckoo Search Optimization Loop)
# ==============================================================================
def run_cuckoo_search():
    nests = initialize_nests(NUM_NESTS, NUM_CUSTOMERS)
    distances = evaluate_nests(nests)

    best_idx = int(np.argmin(distances))
    best_nest = nests[best_idx].copy()
    best_dist = float(distances[best_idx])
    history = []

    print("=== Cuckoo Search (CS) for Shortest Delivery Route ===")
    print(f"Delivery Stops: {len(COORDS)} (1 Depot + {NUM_CUSTOMERS} Customers)")
    print(f"Parameters -> Nests: {NUM_NESTS}, Discovery Prob (pa): {PA}, "
          f"Levy Lambda: {LAMBDA}, Iterations: {MAX_ITER}\n")

    for iteration in range(1, MAX_ITER + 1):
        # Generate new cuckoo solutions via Lévy flights
        for i in range(NUM_NESTS):
            candidate = generate_new_solution(nests[i], best_nest)
            cand_dist = objective_function(candidate)

            # Compare against a randomly chosen nest j
            j = np.random.randint(0, NUM_NESTS)
            if cand_dist < distances[j]:
                nests[j] = candidate
                distances[j] = cand_dist

        # Abandon a fraction pa of the worst nests and evaluate replacements
        nests = abandon_worst_nests(nests, distances, PA)
        distances = evaluate_nests(nests)

        # Track global best solution
        cur_best_idx = int(np.argmin(distances))
        if distances[cur_best_idx] < best_dist:
            best_dist = float(distances[cur_best_idx])
            best_nest = nests[cur_best_idx].copy()

        history.append((iteration, best_dist, float(np.mean(distances))))

        if iteration in (1, 10, 25, 50, 100, 150, 200, 250, MAX_ITER):
            print(f"Iter {iteration:3d} | Best Route Distance: {best_dist:6.2f} km | "
                  f"Avg Nest Distance: {np.mean(distances):6.2f} km")

    return best_nest, best_dist, history


# ==============================================================================
# STEP 8: OUTPUT THE BEST SOLUTION
# ==============================================================================
if __name__ == "__main__":
    optimal_nest, min_distance, _ = run_cuckoo_search()
    optimal_route = decode_route(optimal_nest)

    print("\n--- Final Best Delivery Route ---")
    route_str = " -> ".join(SHORT_NAMES[idx] for idx in optimal_route)
    print(f"Optimal Route      : {route_str}")
    print(f"Total Stops        : {len(COORDS)} stops (Returning to D0 Depot)")
    print(f"Shortest Distance  : {min_distance:.2f} km")

    print("\n--- Delivery Leg-by-Leg Breakdown ---")
    cumulative = 0.0
    for i in range(len(optimal_route) - 1):
        u, v = optimal_route[i], optimal_route[i + 1]
        leg_dist = float(np.linalg.norm(COORDS[v] - COORDS[u]))
        cumulative += leg_dist
        print(f"Leg {i + 1:2d}: {STOP_NAMES[u]:<16} -> {STOP_NAMES[v]:<16} "
              f"| Dist: {leg_dist:5.2f} km | Cumulative: {cumulative:6.2f} km")
