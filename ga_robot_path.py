import numpy as np

# Set random seed for reproducible results (remove or change for different runs)
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Robotic Path Planning & Mathematical Objective)
# ==============================================================================
# 10x10 2D Grid Environment (x from 0 to 9, y from 0 to 9)
GRID_SIZE = 10
START = np.array([0, 0])
GOAL = np.array([9, 9])

# Define static obstacles as (x, y) coordinates on the grid
OBSTACLES = {
    (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),
    (3, 1), (3, 2), (3, 3), (3, 4), (3, 5),
    (5, 4), (5, 5), (5, 6), (5, 7), (5, 8),
    (6, 4), (6, 5), (6, 6), (6, 7), (6, 8),
    (7, 1), (7, 2), (8, 1), (8, 2)
}

NUM_WAYPOINTS = 4  # Intermediate waypoints between START and GOAL


def count_segment_collisions(p1, p2, samples=25):
    """Checks how many sampled points along segment p1->p2 hit an obstacle."""
    collisions = 0
    for t in np.linspace(0.0, 1.0, samples):
        pt = p1 + t * (p2 - p1)
        cell = (int(round(pt[0])), int(round(pt[1])))
        if cell in OBSTACLES:
            collisions += 1
    return collisions


def path_cost(chromosome):
    """
    Mathematical cost function to minimize:
      Cost(P) = Total_Euclidean_Distance(P) + Penalty * Collisions(P)
    """
    full_path = np.vstack([START, chromosome, GOAL])
    total_length = 0.0
    total_collisions = 0

    for i in range(len(full_path) - 1):
        p1, p2 = full_path[i], full_path[i + 1]
        total_length += np.linalg.norm(p2 - p1)
        total_collisions += count_segment_collisions(p1, p2)

    penalty = 200.0 * total_collisions
    return total_length + penalty, total_length, total_collisions


def fitness_function(chromosome):
    """
    Fitness function to maximize (higher fitness = shorter, collision-free path):
      f(P) = 1000 / (1 + Cost(P))
    """
    cost, _, _ = path_cost(chromosome)
    return 1000.0 / (1.0 + cost)


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
POP_SIZE = 100
MUTATION_RATE = 0.20
CROSSOVER_RATE = 0.85
NUM_GENERATIONS = 150
TOURNAMENT_SIZE = 4
ELITE_COUNT = 2


# ==============================================================================
# STEP 3: CREATE INITIAL POPULATION
# ==============================================================================
def create_individual():
    """Generates one chromosome of NUM_WAYPOINTS random (x, y) grid waypoints."""
    waypoints = []
    for _ in range(NUM_WAYPOINTS):
        while True:
            pt = (np.random.randint(0, GRID_SIZE), np.random.randint(0, GRID_SIZE))
            if pt not in OBSTACLES:
                waypoints.append(pt)
                break
    return np.array(waypoints, dtype=int)


def create_initial_population(pop_size):
    return [create_individual() for _ in range(pop_size)]


# ==============================================================================
# STEP 4: EVALUATE FITNESS
# ==============================================================================
def evaluate_population(population):
    return np.array([fitness_function(ind) for ind in population])


# ==============================================================================
# STEP 5: SELECTION (Tournament Selection)
# ==============================================================================
def tournament_selection(population, fitnesses, k=TOURNAMENT_SIZE):
    selected_indices = np.random.choice(len(population), size=k, replace=False)
    best_idx = selected_indices[np.argmax(fitnesses[selected_indices])]
    return population[best_idx].copy()


# ==============================================================================
# STEP 6: CROSSOVER (Single-Point Crossover)
# ==============================================================================
def crossover(parent1, parent2, rate=CROSSOVER_RATE):
    if np.random.rand() < rate:
        point = np.random.randint(1, NUM_WAYPOINTS)
        child1 = np.vstack([parent1[:point], parent2[point:]])
        child2 = np.vstack([parent2[:point], parent1[point:]])
        return child1, child2
    return parent1.copy(), parent2.copy()


# ==============================================================================
# STEP 7: MUTATION (Waypoint Perturbation)
# ==============================================================================
def mutate(individual, rate=MUTATION_RATE):
    mutated = individual.copy()
    for i in range(NUM_WAYPOINTS):
        if np.random.rand() < rate:
            # Perturb waypoint locally or jump to a free cell
            if np.random.rand() < 0.7:
                dx, dy = np.random.randint(-2, 3, size=2)
                nx = int(np.clip(mutated[i, 0] + dx, 0, GRID_SIZE - 1))
                ny = int(np.clip(mutated[i, 1] + dy, 0, GRID_SIZE - 1))
            else:
                nx = np.random.randint(0, GRID_SIZE)
                ny = np.random.randint(0, GRID_SIZE)
            if (nx, ny) not in OBSTACLES:
                mutated[i] = [nx, ny]
    return mutated


# ==============================================================================
# STEP 8: ITERATION (Main Genetic Algorithm Loop)
# ==============================================================================
def run_genetic_algorithm():
    population = create_initial_population(POP_SIZE)
    best_individual = None
    best_fitness = -1.0
    history = []

    print("=== Genetic Algorithm for Robotic Path Optimization ===")
    print(f"Grid Size: {GRID_SIZE}x{GRID_SIZE} | Start: ({int(START[0])}, {int(START[1])}) | Goal: ({int(GOAL[0])}, {int(GOAL[1])})")
    print(f"Parameters -> Pop: {POP_SIZE}, Generations: {NUM_GENERATIONS}, "
          f"Crossover: {CROSSOVER_RATE}, Mutation: {MUTATION_RATE}\n")

    for gen in range(1, NUM_GENERATIONS + 1):
        fitnesses = evaluate_population(population)

        # Track best solution found so far
        gen_best_idx = np.argmax(fitnesses)
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_individual = population[gen_best_idx].copy()

        _, best_len, best_col = path_cost(best_individual)
        history.append((gen, best_fitness, best_len, best_col))

        if gen in (1, 5, 10, 20, 30, 60, 100, NUM_GENERATIONS):
            print(f"Gen {gen:3d} | Best Fitness: {best_fitness:7.3f} | "
                  f"Path Length: {best_len:6.2f} | Collisions: {best_col}")

        # Elitism: preserve top individuals
        elite_indices = np.argsort(fitnesses)[-ELITE_COUNT:]
        new_population = [population[idx].copy() for idx in elite_indices]

        # Generate offspring via selection, crossover, and mutation
        while len(new_population) < POP_SIZE:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(c2))

        population = new_population

    return best_individual, best_fitness, history


# ==============================================================================
# STEP 9: OUTPUT THE BEST SOLUTION & VISUALIZE ROBOT PATH
# ==============================================================================
def render_ascii_map(full_path):
    """Renders the 2D grid showing Start (S), Goal (G), Obstacles (#), and Path (*)."""
    grid = [["." for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    for ox, oy in OBSTACLES:
        grid[oy][ox] = "#"

    # Trace path segments onto the grid
    for i in range(len(full_path) - 1):
        p1, p2 = full_path[i], full_path[i + 1]
        for t in np.linspace(0.0, 1.0, 30):
            pt = p1 + t * (p2 - p1)
            gx, gy = int(round(pt[0])), int(round(pt[1]))
            if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE and grid[gy][gx] == ".":
                grid[gy][gx] = "*"

    # Mark waypoints, start, and goal
    for wx, wy in full_path[1:-1]:
        grid[wy][wx] = "o"
    grid[START[1]][START[0]] = "S"
    grid[GOAL[1]][GOAL[0]] = "G"

    print("\n--- Optimal Robot Path Grid (S=Start, G=Goal, #=Obstacle, */o=Path) ---")
    for y in range(GRID_SIZE - 1, -1, -1):
        row_str = " ".join(grid[y])
        print(f"y={y} | {row_str}")
    print("    +" + "-" * (GRID_SIZE * 2))
    print("      " + " ".join(str(x) for x in range(GRID_SIZE)) + " (x)")


if __name__ == "__main__":
    best_waypoints, best_fit, _ = run_genetic_algorithm()
    _, final_length, final_collisions = path_cost(best_waypoints)
    optimal_path = np.vstack([START, best_waypoints, GOAL])

    print("\n--- Final Best Solution ---")
    # Remove consecutive duplicate waypoints for cleaner path display
    clean_path = [optimal_path[0]]
    for pt in optimal_path[1:]:
        if not np.array_equal(pt, clean_path[-1]):
            clean_path.append(pt)
    path_str = " -> ".join(f"({int(p[0])}, {int(p[1])})" for p in clean_path)
    print(f"Optimal Waypoints  : {path_str}")
    print(f"Total Path Length  : {final_length:.2f} units")
    print(f"Obstacle Collisions: {final_collisions}")
    print(f"Best Fitness Score : {best_fit:.4f}")

    render_ascii_map(optimal_path)
