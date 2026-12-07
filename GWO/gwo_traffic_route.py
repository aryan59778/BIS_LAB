import numpy as np

# Set random seed for reproducible results
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Traffic Congestion Route Optimization)
# ==============================================================================
# 4x4 City Road Intersection Grid: I0 (0,0) Origin -> I15 (3,3) Destination
GRID_COLS = 4
GRID_ROWS = 4
NUM_NODES = GRID_COLS * GRID_ROWS
START_NODE = 0
GOAL_NODE = NUM_NODES - 1

def node_to_coord(idx):
    return (idx % GRID_COLS, idx // GRID_COLS)

def coord_to_node(x, y):
    return y * GRID_COLS + x

# Build directed road network (moving toward destination: East, North, or North-East)
# Each road edge has: (base_time_min, traffic_volume, road_capacity)
ROADS = {}
CONGESTION_PROFILE = {
    # Heavy rush-hour congestion through downtown center (x in {1,2}, y in {1,2})
    (0, 1): (4.0, 95, 100),   (1, 2): (4.0, 140, 100),  (2, 3): (4.0, 75, 100),
    (0, 4): (4.0, 50, 100),   (0, 5): (5.5, 130, 100),
    (1, 5): (4.0, 155, 100),  (1, 6): (5.5, 160, 100),
    (2, 6): (4.0, 150, 100),  (2, 7): (5.5, 90, 100),
    (3, 7): (4.0, 45, 100),
    (4, 5): (4.0, 135, 100),  (4, 8): (4.0, 40, 100),   (4, 9): (5.5, 110, 100),
    (5, 6): (4.0, 175, 100),  (5, 9): (4.0, 150, 100),  (5, 10): (5.5, 180, 100),
    (6, 7): (4.0, 120, 100),  (6, 10): (4.0, 145, 100), (6, 11): (5.5, 85, 100),
    (7, 11): (4.0, 45, 100),
    (8, 9): (4.0, 60, 100),   (8, 12): (4.0, 35, 100),  (8, 13): (5.5, 65, 100),
    (9, 10): (4.0, 140, 100), (9, 13): (4.0, 95, 100),  (9, 14): (5.5, 115, 100),
    (10, 11): (4.0, 70, 100), (10, 14): (4.0, 110, 100),(10, 15): (5.5, 135, 100),
    (11, 15): (4.0, 40, 100),
    (12, 13): (4.0, 35, 100), (13, 14): (4.0, 50, 100), (14, 15): (4.0, 55, 100),
}

ADJACENCY = {i: [] for i in range(NUM_NODES)}
for (u, v), (t0, vol, cap) in CONGESTION_PROFILE.items():
    # BPR (Bureau of Public Roads) congestion travel-time formula:
    # T = t0 * (1 + 0.65 * (volume / capacity)^3)
    travel_time = t0 * (1.0 + 0.65 * ((vol / cap) ** 3))
    ROADS[(u, v)] = {
        "base_time": t0,
        "volume": vol,
        "capacity": cap,
        "congestion_ratio": vol / cap,
        "travel_time": travel_time,
    }
    ADJACENCY[u].append(v)


def decode_route(wolf_position):
    """Decodes a wolf's continuous node-priority vector into a valid city route."""
    route = [START_NODE]
    current = START_NODE
    while current != GOAL_NODE:
        neighbors = ADJACENCY[current]
        # Pick the outgoing road leading to the intersection with highest wolf priority
        best_next = max(neighbors, key=lambda nxt: wolf_position[nxt])
        route.append(best_next)
        current = best_next
    return route


def objective_function(wolf_position):
    """
    Mathematical objective function to minimize:
      Total congested travel time (minutes) along the selected route.
    """
    route = decode_route(wolf_position)
    total_time = 0.0
    for i in range(len(route) - 1):
        total_time += ROADS[(route[i], route[i + 1])]["travel_time"]
    return total_time


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
NUM_WOLVES = 30
MAX_ITER = 80
DIM = NUM_NODES
LB = 0.0
UB = 1.0


# ==============================================================================
# STEP 3: INITIALIZE POPULATION
# ==============================================================================
def initialize_population(num_wolves, dim):
    """Generates initial pack of grey wolves with random continuous positions."""
    return np.random.uniform(LB, UB, size=(num_wolves, dim))


# ==============================================================================
# STEP 4: EVALUATE FITNESS & IDENTIFY ALPHA, BETA, DELTA WOLVES
# ==============================================================================
def evaluate_pack(wolves):
    """Evaluates travel-time fitness for every wolf in the pack."""
    return np.array([objective_function(w) for w in wolves])


# ==============================================================================
# STEP 5 & 6: UPDATE POSITIONS & ITERATE
# ==============================================================================
def run_gwo():
    wolves = initialize_population(NUM_WOLVES, DIM)

    alpha_pos = np.zeros(DIM)
    alpha_score = float("inf")
    beta_pos = np.zeros(DIM)
    beta_score = float("inf")
    delta_pos = np.zeros(DIM)
    delta_score = float("inf")

    history = []

    print("=== Grey Wolf Optimizer (GWO) for Traffic Congestion Route Optimization ===")
    print(f"Road Network: {GRID_COLS}x{GRID_ROWS} Intersections ({len(ROADS)} Directed Roads)")
    print(f"Origin: I0 (0,0) -> Destination: I15 (3,3) | Wolves: {NUM_WOLVES}, Iterations: {MAX_ITER}\n")

    for iteration in range(1, MAX_ITER + 1):
        # Step 4: Evaluate fitness and update Alpha, Beta, Delta hierarchy
        fitnesses = evaluate_pack(wolves)
        for i in range(NUM_WOLVES):
            fit = fitnesses[i]
            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, wolves[i].copy()
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fit, wolves[i].copy()
            elif fit < delta_score:
                delta_score, delta_pos = fit, wolves[i].copy()

        history.append((iteration, alpha_score, float(np.mean(fitnesses))))

        if iteration in (1, 5, 10, 20, 40, 60, MAX_ITER):
            print(f"Iter {iteration:3d} | Alpha Best Time: {alpha_score:6.2f} min | "
                  f"Pack Avg: {np.mean(fitnesses):6.2f} min")

        # Parameter 'a' decreases linearly from 2 to 0
        a = 2.0 - iteration * (2.0 / MAX_ITER)

        # Step 5: Update position of every wolf guided by Alpha, Beta, and Delta
        for i in range(NUM_WOLVES):
            for d in range(DIM):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i, d])
                X1 = alpha_pos[d] - A1 * D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i, d])
                X2 = beta_pos[d] - A2 * D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i, d])
                X3 = delta_pos[d] - A3 * D_delta

                wolves[i, d] = np.clip((X1 + X2 + X3) / 3.0, LB, UB)

    return alpha_pos, alpha_score, history


# ==============================================================================
# STEP 7: OUTPUT THE BEST SOLUTION
# ==============================================================================
if __name__ == "__main__":
    best_wolf, best_time, _ = run_gwo()
    optimal_route = decode_route(best_wolf)

    # Compare against congested downtown diagonal path: I0 -> I5 -> I10 -> I15
    downtown_route = [0, 5, 10, 15]
    downtown_time = sum(ROADS[(downtown_route[i], downtown_route[i + 1])]["travel_time"]
                        for i in range(len(downtown_route) - 1))

    print("\n--- Final Best Traffic-Aware Route ---")
    route_str = " -> ".join(f"I{n}{node_to_coord(n)}" for n in optimal_route)
    print(f"Optimal Route      : {route_str}")
    print(f"Optimal Travel Time: {best_time:.2f} min")
    print(f"Congested Direct   : I0(0,0)->I5(1,1)->I10(2,2)->I15(3,3) = {downtown_time:.2f} min")
    print(f"Time Saved by GWO  : {downtown_time - best_time:.2f} min "
          f"({((downtown_time - best_time) / downtown_time) * 100:.1f}% faster)")

    print("\n--- Road Segment Breakdown ---")
    cum_time = 0.0
    for i in range(len(optimal_route) - 1):
        u, v = optimal_route[i], optimal_route[i + 1]
        info = ROADS[(u, v)]
        cum_time += info["travel_time"]
        load_pct = int(info["congestion_ratio"] * 100)
        status = "FREE FLOW" if load_pct < 70 else ("MODERATE" if load_pct <= 100 else "CONGESTED")
        print(f"Leg {i + 1}: I{u:<2d} -> I{v:<2d} | Traffic: {load_pct:3d}% ({status:<9}) "
              f"| Time: {info['travel_time']:5.2f} min | Total: {cum_time:5.2f} min")
