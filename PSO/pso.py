import numpy as np


gen_data = np.array([
    [0.004, 5.3, 500, 100, 600],  
    [0.006, 5.5, 400, 100, 400],  
    [0.009, 5.8, 200, 50,  300]   
])

P_demand = 800  # Total required power demand (MW)
num_gens = len(gen_data)

# Extract coefficients and boundaries
a_coeff = gen_data[:, 0]
b_coeff = gen_data[:, 1]
c_coeff = gen_data[:, 2]
p_min = gen_data[:, 3]
p_max = gen_data[:, 4]


def objective_function(P):
    """Calculates fuel cost + penalty for power balance mismatch."""
    
    P = np.clip(P, p_min, p_max)
    
    
    fuel_cost = np.sum(a_coeff * (P**2) + b_coeff * P + c_coeff)
    
    
    mismatch = abs(np.sum(P) - P_demand)
    penalty = 1e5 * (mismatch ** 2)  
    
    return fuel_cost + penalty


num_particles = 40
max_iter = 100
w = 0.7                                                                
c1 = 1.5      
c2 = 1.5      


positions = np.zeros((num_particles, num_gens))
for i in range(num_gens):
    positions[:, i] = np.random.uniform(p_min[i], p_max[i], num_particles)


for i in range(num_particles):
    positions[i, :] = positions[i, :] * (P_demand / np.sum(positions[i, :]))
    positions[i, :] = np.clip(positions[i, :], p_min, p_max)

velocities = np.random.uniform(-10, 10, (num_particles, num_gens))


personal_best_positions = np.copy(positions)
personal_best_scores = np.array([objective_function(p) for p in positions])

global_best_idx = np.argmin(personal_best_scores)
global_best_position = np.copy(personal_best_positions[global_best_idx])
global_best_score = personal_best_scores[global_best_idx]

# PSO Main Optimization Loop
for iteration in range(max_iter):
    for i in range(num_particles):
        # Update Velocity
        r1, r2 = np.random.rand(num_gens), np.random.rand(num_gens)
        cognitive = c1 * r1 * (personal_best_positions[i] - positions[i])
        social = c2 * r2 * (global_best_position - positions[i])
        velocities[i] = w * velocities[i] + cognitive + social
        
        # Update Position
        positions[i] += velocities[i]
        positions[i] = np.clip(positions[i], p_min, p_max) # Enforce physical bounds
        
        # Evaluate new fitness
        current_score = objective_function(positions[i])
        
        # Update Personal Best
        if current_score < personal_best_scores[i]:
            personal_best_scores[i] = current_score
            personal_best_positions[i] = np.copy(positions[i])
            
            # Update Global Best
            if current_score < global_best_score:
                global_best_score = current_score
                global_best_position = np.copy(positions[i])

# ==========================================
# 4. FINAL OUTPUT DISPLAY
# ==========================================
optimal_generation = np.clip(global_best_position, p_min, p_max)
min_fuel_cost = np.sum(a_coeff * (optimal_generation**2) + b_coeff * optimal_generation + c_coeff)

print("--- Optimization Results ---")
for idx, power in enumerate(optimal_generation):
    print(f"Generator {idx+1} Output: {power:.2f} MW")

print(f"\nTotal Dispatched Power: {np.sum(optimal_generation):.2f} MW (Target: {P_demand} MW)")
print(f"Minimized Total Fuel Cost: ${min_fuel_cost:.2f}/hr")
