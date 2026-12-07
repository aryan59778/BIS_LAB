import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Set random seed for reproducible results
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Closed-Loop AI-Driven Lab Division Optimization)
# ==============================================================================
# A closed-loop autonomous AI lab operates 4 coupled divisions:
#   0: Sample Preparation   (target ideal share ~ 20%)
#   1: Automated Synthesis    (target ideal share ~ 30%)
#   2: High-Throughput Assay  (target ideal share ~ 28%)
#   3: AI Inference & Control (target ideal share ~ 22%)
DIVISIONS = [
    "Sample Prep",
    "Auto Synthesis",
    "HT Assay",
    "AI Feedback"
]
NUM_DIVISIONS = len(DIVISIONS)

# Target total closed-loop lab throughput capacity (tasks/hour)
TARGET_THROUGHPUT = 200.0
# Optimal pipeline balance weights & processing cost factors per division
IDEAL_WEIGHTS = np.array([0.20, 0.30, 0.28, 0.22])
ENERGY_COEFFS = np.array([1.10, 1.45, 1.30, 0.95])


def objective_function(allocation):
    """
    Mathematical closed-loop cost function to minimize:
      1. Closed-Loop Throughput Tracking Error: (sum(x) - TARGET_THROUGHPUT)^2
      2. Inter-Division Pipeline Imbalance (bottleneck penalty)
      3. Operational Energy & Latency Cost across divisions
    """
    x = np.clip(allocation, 5.0, 120.0)
    total_cap = np.sum(x)

    # 1. Closed-loop feedback error against target throughput
    tracking_error = 2.5 * ((total_cap - TARGET_THROUGHPUT) ** 2)

    # 2. Pipeline stage bottleneck imbalance penalty
    ideal_alloc = TARGET_THROUGHPUT * IDEAL_WEIGHTS
    imbalance_penalty = 4.0 * np.sum((x - ideal_alloc) ** 2)

    # 3. Division energy/compute cost
    energy_cost = 0.05 * np.sum(ENERGY_COEFFS * (x ** 1.2))

    return float(tracking_error + imbalance_penalty + energy_cost)


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
GRID_ROWS = 6
GRID_COLS = 6
NUM_CELLS = GRID_ROWS * GRID_COLS      # 36 parallel cells
NEIGHBORHOOD = "Von Neumann (N, S, E, W)"
MAX_ITER = 80
DIFFUSION_RATE = 0.45
MUTATION_STD = 1.5
LB, UB = 10.0, 100.0


# ==============================================================================
# STEP 3: INITIALIZE POPULATION (2D Cellular Grid of Lab Division States)
# ==============================================================================
def initialize_cellular_grid(rows, cols, dim):
    """Generates a 2D grid of cells with random division allocations."""
    return np.random.uniform(LB, UB, size=(rows, cols, dim))


# ==============================================================================
# STEP 4: EVALUATE FITNESS (Parallel Evaluation Across Cellular Grid)
# ==============================================================================
def evaluate_grid_parallel(grid):
    """Evaluates all cells in parallel using a thread pool."""
    flat_cells = [grid[r, c] for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        scores = list(executor.map(objective_function, flat_cells))
    return np.array(scores).reshape(GRID_ROWS, GRID_COLS)


# ==============================================================================
# STEP 5: UPDATE STATES (Neighbor Diffusion Rules on Toroidal Grid)
# ==============================================================================
def get_von_neumann_neighbors(r, c):
    """Returns cell (r, c) and its 4 toroidal Von Neumann neighbors (N, S, E, W)."""
    return [
        (r, c),
        ((r - 1) % GRID_ROWS, c),
        ((r + 1) % GRID_ROWS, c),
        (r, (c - 1) % GRID_COLS),
        (r, (c + 1) % GRID_COLS),
    ]


def update_cell_state(args):
    """Updates one cell synchronously by diffusing from its fittest neighbor."""
    r, c, grid, fitness_grid, global_best_state, iteration, iter_ratio = args
    neighbors = get_von_neumann_neighbors(r, c)

    # Find best neighbor in Von Neumann neighborhood
    best_nr, best_nc = min(neighbors, key=lambda pos: fitness_grid[pos[0], pos[1]])
    best_neighbor_state = grid[best_nr, best_nc]

    current_state = grid[r, c]
    # Thread-safe deterministic RNG per cell & iteration
    rng = np.random.default_rng(42000 + iteration * 100 + r * GRID_COLS + c)
    r1 = rng.random(NUM_DIVISIONS)
    r2 = rng.random(NUM_DIVISIONS)
    noise = rng.normal(0.0, MUTATION_STD * (1.0 - 0.8 * iter_ratio), size=NUM_DIVISIONS)

    new_state = (
        current_state
        + DIFFUSION_RATE * r1 * (best_neighbor_state - current_state)
        + 0.25 * r2 * (global_best_state - current_state)
        + noise
    )
    return np.clip(new_state, LB, UB)


def update_grid_parallel(grid, fitness_grid, global_best_state, iteration, iter_ratio):
    """Synchronous parallel state update for all cells on the 2D cellular grid."""
    tasks = [
        (r, c, grid, fitness_grid, global_best_state, iteration, iter_ratio)
        for r in range(GRID_ROWS) for c in range(GRID_COLS)
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        updated = list(executor.map(update_cell_state, tasks))
    return np.array(updated).reshape(GRID_ROWS, GRID_COLS, NUM_DIVISIONS)


# ==============================================================================
# STEP 6: ITERATE (Main Parallel Cellular Optimization Loop)
# ==============================================================================
def run_parallel_cellular_algorithm():
    grid = initialize_cellular_grid(GRID_ROWS, GRID_COLS, NUM_DIVISIONS)
    best_state = None
    best_cost = float("inf")
    history = []

    print("=== Parallel Cellular Algorithm: Closed-Loop AI-Driven Lab Division ===")
    print(f"Cellular Grid: {GRID_ROWS}x{GRID_COLS} ({NUM_CELLS} Parallel Cells) | "
          f"Neighborhood: {NEIGHBORHOOD}")
    print(f"Target Lab Throughput: {TARGET_THROUGHPUT:.0f} tasks/hr | Iterations: {MAX_ITER}\n")

    for iteration in range(1, MAX_ITER + 1):
        fitness_grid = evaluate_grid_parallel(grid)

        min_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
        iter_best_cost = float(fitness_grid[min_idx])
        if iter_best_cost < best_cost:
            best_cost = iter_best_cost
            best_state = grid[min_idx].copy()

        avg_cost = float(np.mean(fitness_grid))
        history.append((iteration, best_cost, avg_cost))

        if iteration in (1, 5, 10, 20, 40, 60, MAX_ITER):
            print(f"Iter {iteration:3d} | Best Closed-Loop Cost: {best_cost:9.2f} | "
                  f"Grid Avg Cost: {avg_cost:9.2f}")

        grid = update_grid_parallel(grid, fitness_grid, best_state, iteration, iteration / MAX_ITER)

    final_fitness_grid = evaluate_grid_parallel(grid)
    return best_state, best_cost, final_fitness_grid, history


# ==============================================================================
# STEP 7: OUTPUT THE BEST SOLUTION
# ==============================================================================
if __name__ == "__main__":
    optimal_alloc, min_cost, final_grid, _ = run_parallel_cellular_algorithm()
    total_throughput = float(np.sum(optimal_alloc))
    tracking_err = abs(total_throughput - TARGET_THROUGHPUT)

    print("\n--- Optimal Closed-Loop AI Lab Division Allocation ---")
    for idx, div_name in enumerate(DIVISIONS):
        ideal_val = TARGET_THROUGHPUT * IDEAL_WEIGHTS[idx]
        share_pct = (optimal_alloc[idx] / total_throughput) * 100.0
        print(f"Division {idx + 1} ({div_name:<14}): {optimal_alloc[idx]:6.2f} tasks/hr "
              f"({share_pct:5.1f}% | Target: {ideal_val:5.1f})")

    print(f"\nTotal Lab Throughput   : {total_throughput:.2f} tasks/hr (Target: {TARGET_THROUGHPUT:.0f})")
    print(f"Closed-Loop Error      : {tracking_err:.2f} tasks/hr")
    print(f"Minimized System Cost  : {min_cost:.2f}")
