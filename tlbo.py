# tlbo.py

import numpy as np
import random
import math

from watermark import embed_bits_into_positions, extract_bits_from_positions
from attacks import (
    simulate_deletion_attack,
    simulate_alteration_attack,
    simulate_insertion_attack
)

# -------------------------------------------------
# FITNESS FUNCTION (STRICTLY AS PER PPT)
# -------------------------------------------------
def evaluate_solution_positions(df, positions, watermark_bits,
                                deletion_attack_rate=0.1,
                                alteration_attack_rate=0.15,
                                insertion_attack_rate=0.1):

    # -----------------------------
    # Step 1: Embed watermark
    # -----------------------------
    df_wm, _ = embed_bits_into_positions(df, positions, watermark_bits)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # -----------------------------
    # Step 2: Distortion Calculation
    # -----------------------------
    rels = []
    for c in numeric_cols:
        orig = df[c].astype(float)
        new = df_wm[c].astype(float)
        rels.append(((abs(new - orig) / (abs(orig) + 1e-6)).mean()))

    distortion = float(np.mean(rels))

    # -----------------------------
    # Step 3: Apply Attacks (PPT workflow)
    # -----------------------------
    df_attacked, _ = simulate_deletion_attack(df_wm, deletion_attack_rate)
    df_attacked = simulate_insertion_attack(df_attacked, insertion_attack_rate)
    df_attacked = simulate_alteration_attack(df_attacked, alteration_attack_rate)

    # -----------------------------
    # Step 4: Extraction after attack
    # -----------------------------
    try:
        bits_ext = extract_bits_from_positions(df_attacked, positions)
        robustness = sum(1 for x, y in zip(bits_ext, watermark_bits) if x == y) / len(watermark_bits)
    except:
        robustness = 0.0

    # -----------------------------
    # Step 5: FITNESS (PPT FORMULA)
    # F = α * Robustness + (1-α)*(1 - Distortion)
    # -----------------------------
    alpha = 0.7
    fitness = alpha * robustness + (1 - alpha) * (1 - distortion)

    return {
        'fitness': fitness,
        'robustness': robustness,
        'distortion': distortion
    }


# -------------------------------------------------
# INITIAL POPULATION (Learners)
# Each learner = list of positions indices
# -------------------------------------------------
def initialize_population(pop_size, possible_positions, watermark_length, seed=123):
    rng = np.random.RandomState(seed)
    pop = []

    for _ in range(pop_size):
        if len(possible_positions) >= watermark_length:
            indices = rng.choice(len(possible_positions), size=watermark_length, replace=False)
        else:
            indices = rng.choice(len(possible_positions), size=watermark_length, replace=True)

        pop.append(list(indices))

    return pop


# -------------------------------------------------
# Decode indices → actual (row, column) positions
# -------------------------------------------------
def decode_solution(solution, possible_positions):
    return [possible_positions[i] for i in solution]


# -------------------------------------------------
# TLBO OPTIMIZATION (AS PER PPT)
# -------------------------------------------------
def tlbo_optimize(df, watermark_bits, possible_positions,
                  iter_max=20, pop_size=20, seed=123):

    watermark_len = len(watermark_bits)

    # Initialize learners
    pop = initialize_population(pop_size, possible_positions, watermark_len, seed)

    # Fitness evaluation
    def eval_sol(sol):
        positions = decode_solution(sol, possible_positions)
        return evaluate_solution_positions(df, positions, watermark_bits)['fitness']

    fitness = [eval_sol(sol) for sol in pop]

    # Best learner (Teacher)
    best_idx = int(np.argmax(fitness))
    best = pop[best_idx]
    best_score = fitness[best_idx]

    # -------------------------------------------------
    # TLBO Iterations
    # -------------------------------------------------
    for _ in range(iter_max):

        pop_array = np.array(pop, dtype=float)
        mean = np.mean(pop_array, axis=0)

        teacher_idx = int(np.argmax(fitness))
        teacher = pop[teacher_idx]
        teacher_vec = np.array(teacher, dtype=float)

        # -----------------------------
        # TEACHER PHASE (PPT formula)
        # Xnew = Xold + r*(Xteacher - TF*Xmean)
        # -----------------------------
        new_pop = []

        for Xi in pop:
            Xi_vec = np.array(Xi, dtype=float)

            TF = 1 if random.random() < 0.5 else 2
            r = np.random.rand(watermark_len)

            Xnew = Xi_vec + r * (teacher_vec - TF * mean)

            # Convert to valid indices
            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)

            new_pop.append(list(Xnew))

        pop = new_pop

        # -----------------------------
        # LEARNER PHASE (PPT rule)
        # -----------------------------
        for i in range(len(pop)):

            j = i
            while j == i:
                j = random.randrange(len(pop))

            Xi = np.array(pop[i], dtype=float)
            Xj = np.array(pop[j], dtype=float)

            r = np.random.rand(watermark_len)

            if fitness[i] > fitness[j]:
                Xnew = Xi + r * (Xi - Xj)
            else:
                Xnew = Xi + r * (Xj - Xi)

            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)
            new_sol = list(Xnew)

            new_fit = eval_sol(new_sol)

            if new_fit > fitness[i]:
                pop[i] = new_sol
                fitness[i] = new_fit

        # -----------------------------
        # Update Best Solution
        # -----------------------------
        current_best_idx = int(np.argmax(fitness))

        if fitness[current_best_idx] > best_score:
            best_score = fitness[current_best_idx]
            best = pop[current_best_idx]

    # Decode final positions
    best_positions = decode_solution(best, possible_positions)

    return best_positions, best_score