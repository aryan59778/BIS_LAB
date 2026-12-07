import numpy as np

# Set random seed for reproducible results
np.random.seed(42)

# ==============================================================================
# STEP 1: DEFINE THE PROBLEM (Dynamic & Inducible Control System)
# ==============================================================================
BASES = ["A", "C", "G", "T"]  # Biological DNA alphabet (base-4 encoding)
NUM_GENES = 4                 # 4 functional genes: Kp, Ki, Kd, Inducer_Gain
BASES_PER_GENE = 8            # 8 nucleotides per gene
SEQ_LENGTH = NUM_GENES * BASES_PER_GENE  # 32-nucleotide genetic sequence

# Dynamic Inducible Control simulation horizon (50 time steps, dt = 0.5s)
DT = 0.5
TIME_STEPS = 60
TIME_AXIS = np.arange(TIME_STEPS) * DT

# Dynamic Setpoint & External Inducer Signal profile
SETPOINT = np.zeros(TIME_STEPS)
INDUCER = np.zeros(TIME_STEPS)
for t in range(TIME_STEPS):
    if t < 10:
        SETPOINT[t], INDUCER[t] = 0.10, 0.0   # Basal uninduced state
    elif t < 35:
        SETPOINT[t], INDUCER[t] = 1.00, 1.0   # External Inducer ON (Step Up)
    else:
        SETPOINT[t], INDUCER[t] = 0.55, 0.5   # Dynamic Inducer Modulation (Step Down)

# Parameter decoding ranges for translated proteins
PARAM_BOUNDS = [
    (0.1, 6.0),   # Gene 1 -> Kp (Proportional expression gain)
    (0.05, 3.5),  # Gene 2 -> Ki (Integral accumulation gain)
    (0.0, 2.5),   # Gene 3 -> Kd (Derivative damping gain)
    (0.1, 2.5),   # Gene 4 -> Gamma (Inducible promoter sensitivity)
]


# ==============================================================================
# STEP 8 (HELPER): GENE EXPRESSION (Translate DNA Sequence -> Functional Proteins)
# ==============================================================================
def express_genes(dna_sequence):
    """
    Translates a 32-base DNA sequence (4 genes x 8 nucleotides) into functional
    dynamic & inducible controller parameters: (Kp, Ki, Kd, Gamma).
    """
    proteins = []
    max_gene_val = (4 ** BASES_PER_GENE) - 1

    for g in range(NUM_GENES):
        gene_slice = dna_sequence[g * BASES_PER_GENE:(g + 1) * BASES_PER_GENE]
        # Convert base-4 codon sequence into normalized expression level [0, 1]
        raw_val = 0
        for base in gene_slice:
            raw_val = raw_val * 4 + int(base)
        norm_val = raw_val / max_gene_val

        low, high = PARAM_BOUNDS[g]
        proteins.append(low + norm_val * (high - low))

    return tuple(proteins)


def simulate_inducible_control(proteins):
    """Simulates closed-loop dynamic & inducible plant response for expressed proteins."""
    kp, ki, kd, gamma = proteins
    y = np.zeros(TIME_STEPS)
    y[0] = 0.10
    integral_err = 0.0
    prev_err = SETPOINT[0] - y[0]

    total_itae = 0.0
    overshoot_penalty = 0.0

    for t in range(TIME_STEPS - 1):
        err = SETPOINT[t] - y[t]
        integral_err = np.clip(integral_err + err * DT, -5.0, 5.0)
        deriv_err = (err - prev_err) / DT
        prev_err = err

        # Dynamic + Inducible control law
        control_signal = (
            kp * err
            + ki * integral_err
            + kd * deriv_err
            + gamma * INDUCER[t] * (SETPOINT[t] - 0.5 * y[t])
        )
        control_signal = float(np.clip(control_signal, -2.5, 4.5))

        # First-order biological/process dynamics
        dy = (-0.45 * y[t] + 0.65 * control_signal) * DT
        y[t + 1] = max(0.0, y[t] + dy)

        # Accumulate ITAE (Integral of Time-weighted Absolute Error)
        total_itae += TIME_AXIS[t] * abs(err) * DT
        if t >= 10 and y[t + 1] > SETPOINT[t] + 0.02:
            overshoot_penalty += 4.0 * (y[t + 1] - SETPOINT[t])

    cost = total_itae + overshoot_penalty
    return cost, y


# ==============================================================================
# STEP 2: INITIALIZE PARAMETERS
# ==============================================================================
POP_SIZE = 60
MUTATION_RATE = 0.08
CROSSOVER_RATE = 0.85
NUM_GENERATIONS = 100
ELITE_COUNT = 2
TOURNAMENT_K = 3


# ==============================================================================
# STEP 3: INITIALIZE POPULATION (Random Genetic Sequences)
# ==============================================================================
def initialize_population(pop_size, seq_len):
    """Generates initial population of random base-4 DNA genetic sequences."""
    return np.random.randint(0, 4, size=(pop_size, seq_len))


# ==============================================================================
# STEP 4: EVALUATE FITNESS
# ==============================================================================
def evaluate_sequence(dna_seq):
    """Expresses DNA into proteins, simulates dynamic control, returns fitness."""
    proteins = express_genes(dna_seq)
    cost, _ = simulate_inducible_control(proteins)
    return 1000.0 / (1.0 + cost)


def evaluate_population(population):
    return np.array([evaluate_sequence(seq) for seq in population])


# ==============================================================================
# STEP 5: SELECTION (Tournament Selection)
# ==============================================================================
def select_parent(population, fitnesses):
    candidates = np.random.choice(len(population), size=TOURNAMENT_K, replace=False)
    best_idx = candidates[np.argmax(fitnesses[candidates])]
    return population[best_idx].copy()


# ==============================================================================
# STEP 6: CROSSOVER (Two-Point Genetic Crossover)
# ==============================================================================
def crossover(seq1, seq2, rate=CROSSOVER_RATE):
    if np.random.rand() < rate:
        p1, p2 = sorted(np.random.choice(range(1, SEQ_LENGTH), size=2, replace=False))
        c1 = np.concatenate([seq1[:p1], seq2[p1:p2], seq1[p2:]])
        c2 = np.concatenate([seq2[:p1], seq1[p1:p2], seq2[p2:]])
        return c1, c2
    return seq1.copy(), seq2.copy()


# ==============================================================================
# STEP 7: MUTATION (Point Nucleotide Mutation)
# ==============================================================================
def mutate(seq, rate=MUTATION_RATE):
    mutated = seq.copy()
    for i in range(SEQ_LENGTH):
        if np.random.rand() < rate:
            mutated[i] = np.random.randint(0, 4)
    return mutated


# ==============================================================================
# STEP 9: ITERATE (Main Gene Expression Algorithm Loop)
# ==============================================================================
def format_dna(seq):
    return "".join(BASES[int(b)] for b in seq)


def run_gea():
    population = initialize_population(POP_SIZE, SEQ_LENGTH)
    best_seq = None
    best_fitness = -1.0
    history = []

    print("=== Gene Expression Algorithm (GEA): Dynamic & Inducible Control ===")
    print(f"DNA Sequence: {SEQ_LENGTH} Bases ({NUM_GENES} Genes x {BASES_PER_GENE} Bases) | "
          f"Pop: {POP_SIZE}, Gen: {NUM_GENERATIONS}, Mut: {MUTATION_RATE}, Cross: {CROSSOVER_RATE}\n")

    for gen in range(1, NUM_GENERATIONS + 1):
        fitnesses = evaluate_population(population)

        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = float(fitnesses[gen_best_idx])
            best_seq = population[gen_best_idx].copy()

        best_proteins = express_genes(best_seq)
        best_cost, _ = simulate_inducible_control(best_proteins)
        history.append((gen, best_fitness, best_cost))

        if gen in (1, 5, 10, 20, 40, 60, 80, NUM_GENERATIONS):
            print(f"Gen {gen:3d} | Best Fitness: {best_fitness:7.3f} | "
                  f"Control Cost (ITAE): {best_cost:6.3f} | "
                  f"Kp={best_proteins[0]:.2f}, Ki={best_proteins[1]:.2f}, "
                  f"Kd={best_proteins[2]:.2f}, Gamma={best_proteins[3]:.2f}")

        # Elitism + Selection + Crossover + Mutation
        elite_indices = np.argsort(fitnesses)[-ELITE_COUNT:]
        new_pop = [population[idx].copy() for idx in elite_indices]

        while len(new_pop) < POP_SIZE:
            p1 = select_parent(population, fitnesses)
            p2 = select_parent(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_pop.append(mutate(c1))
            if len(new_pop) < POP_SIZE:
                new_pop.append(mutate(c2))

        population = np.array(new_pop)

    return best_seq, best_fitness, history


# ==============================================================================
# STEP 10: OUTPUT THE BEST SOLUTION
# ==============================================================================
if __name__ == "__main__":
    optimal_dna, best_fit, _ = run_gea()
    optimal_proteins = express_genes(optimal_dna)
    final_cost, response_y = simulate_inducible_control(optimal_proteins)
    dna_str = format_dna(optimal_dna)

    print("\n--- Best Expressed Dynamic & Inducible Controller ---")
    print(f"Optimal DNA Sequence : {dna_str[:8]}-{dna_str[8:16]}-{dna_str[16:24]}-{dna_str[24:]}")
    print(f"Gene 1 -> Kp (Prop)  : {optimal_proteins[0]:.4f}")
    print(f"Gene 2 -> Ki (Integ) : {optimal_proteins[1]:.4f}")
    print(f"Gene 3 -> Kd (Deriv) : {optimal_proteins[2]:.4f}")
    print(f"Gene 4 -> Inducer (G): {optimal_proteins[3]:.4f}")
    print(f"Minimized ITAE Cost  : {final_cost:.4f}")
    print(f"Best Fitness Score   : {best_fit:.4f}")
    print(f"Steady Response Check: Basal={response_y[8]:.3f} (Target 0.10) | "
          f"Induced={response_y[30]:.3f} (Target 1.00) | Modulated={response_y[-1]:.3f} (Target 0.55)")
