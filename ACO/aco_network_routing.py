import numpy as np

# Set random seed for reproducible results
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Network Packet Transfer via TSP)
# ==============================================================================
# 10 Network Routers/Nodes with (x, y) topology coordinates (in ms/km scale)
ROUTERS = {
    "R0 (Gateway)": (10, 15),
    "R1 (Core-A)":  (25, 70),
    "R2 (Edge-1)":  (15, 45),
    "R3 (Core-B)":  (50, 85),
    "R4 (Switch)":  (45, 50),
    "R5 (Edge-2)":  (35, 20),
    "R6 (Server-1)":(75, 75),
    "R7 (Relay)":   (85, 45),
    "R8 (Server-2)":(70, 15),
    "R9 (Backup)":  (90, 85),
}

ROUTER_NAMES = list(ROUTERS.keys())
SHORT_NAMES = [name.split()[0] for name in ROUTER_NAMES]
COORDS = np.array(list(ROUTERS.values()), dtype=float)
NUM_ROUTERS = len(COORDS)

# Compute pairwise Euclidean distance / transmission latency matrix
dist_matrix = np.zeros((NUM_ROUTERS, NUM_ROUTERS))
for i in range(NUM_ROUTERS):
    for j in range(NUM_ROUTERS):
        if i != j:
            dist_matrix[i, j] = np.linalg.norm(COORDS[i] - COORDS[j])
        else:
            dist_matrix[i, j] = np.inf  # Prevent self-loops

# Heuristic visibility matrix: eta[i, j] = 1 / distance[i, j]
eta = 1.0 / dist_matrix


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
NUM_ANTS = 20
ALPHA = 1.0              # Importance of pheromone trail
BETA = 2.0               # Importance of heuristic information (1 / latency)
RHO = 0.5                # Pheromone evaporation rate
Q = 100.0                # Pheromone deposit constant
INITIAL_PHEROMONE = 1.0  # Initial pheromone value on all links
NUM_ITERATIONS = 100

pheromone = np.full((NUM_ROUTERS, NUM_ROUTERS), INITIAL_PHEROMONE)
np.fill_diagonal(pheromone, 0.0)


# ==============================================================================
# STEP 3: CONSTRUCT SOLUTIONS (Probabilistic Ant Routing)
# ==============================================================================
def calculate_tour_length(tour):
    """Calculates total distance/latency of a closed-loop packet route."""
    total = 0.0
    for i in range(len(tour) - 1):
        total += dist_matrix[tour[i], tour[i + 1]]
    return total


def construct_ant_tour(start_node=0):
    """Constructs a full TSP tour for one ant using pheromone and heuristic info."""
    tour = [start_node]
    visited = {start_node}

    while len(tour) < NUM_ROUTERS:
        current = tour[-1]
        unvisited = [node for node in range(NUM_ROUTERS) if node not in visited]

        # Compute transition desirability: (tau^alpha) * (eta^beta)
        tau_vals = np.array([pheromone[current, nxt] ** ALPHA for nxt in unvisited])
        eta_vals = np.array([eta[current, nxt] ** BETA for nxt in unvisited])
        weights = tau_vals * eta_vals

        if np.sum(weights) == 0:
            probs = np.ones(len(unvisited)) / len(unvisited)
        else:
            probs = weights / np.sum(weights)

        next_node = int(np.random.choice(unvisited, p=probs))
        tour.append(next_node)
        visited.add(next_node)

    # Return to origin router R0 to complete closed-loop packet transfer
    tour.append(start_node)
    return tour


# ==============================================================================
# STEP 4: UPDATE PHEROMONES
# ==============================================================================
def update_pheromones(all_tours, all_lengths):
    """Applies pheromone evaporation and deposits pheromone based on tour quality."""
    global pheromone
    # Evaporation across all network links
    pheromone *= (1.0 - RHO)

    # Deposit pheromone proportional to 1 / tour_length
    for tour, length in zip(all_tours, all_lengths):
        deposit = Q / length
        for i in range(len(tour) - 1):
            u, v = tour[i], tour[i + 1]
            pheromone[u, v] += deposit
            pheromone[v, u] += deposit


# ==============================================================================
# STEP 5: ITERATE (Main ACO Optimization Loop)
# ==============================================================================
def run_aco():
    best_tour = None
    best_length = float("inf")
    history = []

    print("=== Ant Colony Optimization (ACO) for Network Packet Transfer (TSP) ===")
    print(f"Network Nodes: {NUM_ROUTERS} Routers | Origin: {ROUTER_NAMES[0]}")
    print(f"Parameters -> Ants: {NUM_ANTS}, Alpha: {ALPHA}, Beta: {BETA}, "
          f"Rho: {RHO}, Init Pheromone: {INITIAL_PHEROMONE}, Iterations: {NUM_ITERATIONS}\n")

    for iteration in range(1, NUM_ITERATIONS + 1):
        all_tours = []
        all_lengths = []

        # Each ant constructs a packet transfer route
        for _ in range(NUM_ANTS):
            tour = construct_ant_tour(start_node=0)
            length = calculate_tour_length(tour)
            all_tours.append(tour)
            all_lengths.append(length)

            if length < best_length:
                best_length = length
                best_tour = tour.copy()

        # Update pheromone trails on network links
        update_pheromones(all_tours, all_lengths)

        iter_best = min(all_lengths)
        history.append((iteration, best_length, iter_best))

        if iteration in (1, 5, 10, 20, 40, 60, 80, NUM_ITERATIONS):
            print(f"Iter {iteration:3d} | Best Tour Latency/Dist: {best_length:6.2f} ms | "
                  f"Iter Best: {iter_best:6.2f} ms")

    return best_tour, best_length, history


# ==============================================================================
# STEP 6: OUTPUT THE BEST SOLUTION
# ==============================================================================
if __name__ == "__main__":
    optimal_tour, optimal_length, _ = run_aco()

    print("\n--- Optimal Network Packet Transfer Route ---")
    route_str = " -> ".join(SHORT_NAMES[idx] for idx in optimal_tour)
    print(f"Optimal Route      : {route_str}")
    print(f"Total Hop Count    : {len(optimal_tour) - 1} hops (Closed Loop)")
    print(f"Min Total Latency  : {optimal_length:.2f} ms")

    print("\n--- Hop-by-Hop Packet Transfer Breakdown ---")
    cumulative = 0.0
    for i in range(len(optimal_tour) - 1):
        u, v = optimal_tour[i], optimal_tour[i + 1]
        hop_dist = dist_matrix[u, v]
        cumulative += hop_dist
        print(f"Hop {i + 1:2d}: {ROUTER_NAMES[u]:<14} -> {ROUTER_NAMES[v]:<14} "
              f"| Link Cost: {hop_dist:5.2f} ms | Cumulative: {cumulative:6.2f} ms")
