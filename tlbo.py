import numpy as np
import random
import math

from watermark import embed_bits_into_positions, extract_bits_from_positions
from attacks import simulate_deletion_attack, simulate_alteration_attack, simulate_insertion_attack

# -------------------------------------------------
# FITNESS FUNCTION (ATTACK-AWARE)
# -------------------------------------------------
def evaluate_solution_positions(df, positions, watermark_bits,
                                deletion_attack_rate=0.1,
                                alteration_attack_rate=0.15,
                                insertion_attack_rate=0.1):

    df_wm, _ = embed_bits_into_positions(df, positions, watermark_bits)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Distortion
    rels = []
    for c in numeric_cols:
        orig = df[c].astype(float)
        new = df_wm[c].astype(float)
        rels.append(((abs(new - orig) / (abs(orig) + 1e-6)).mean()))
    distortion = float(np.mean(rels))

    # -----------------------------
    # ATTACK PIPELINE
    # -----------------------------
    df_attacked, _ = simulate_deletion_attack(df_wm, deletion_attack_rate)
    df_attacked = simulate_insertion_attack(df_attacked, insertion_attack_rate)
    df_attacked = simulate_alteration_attack(df_attacked, alteration_attack_rate)

    # Extraction after attack
    try:
        bits_ext = extract_bits_from_positions(df_attacked, positions)
        robustness = sum(1 for x, y in zip(bits_ext, watermark_bits) if x == y) / len(watermark_bits)
    except:
        robustness = 0.0

    # Security
    pos_rows = [r for r, a in positions]
    security = len(set(pos_rows)) / max(1, len(df))

    # Fitness
    alpha, beta, gamma = 0.6, 0.3, 0.1
    fitness = alpha * robustness + beta * security - gamma * distortion

    return {
        'fitness': fitness,
        'robustness': robustness,
        'distortion': distortion,
        'security': security
    }


# -------------------------------------------------
# INITIAL POPULATION
# -------------------------------------------------
def initialize_population(pop_size, possible_positions, watermark_length, seed=123):
    rng = np.random.RandomState(seed)
    pop = []

    for _ in range(pop_size):
        indices = rng.choice(len(possible_positions), size=watermark_length, replace=False)
        pop.append(list(indices))

    return pop


def decode_solution(solution, possible_positions):
    return [possible_positions[i] for i in solution]


# -------------------------------------------------
# TLBO OPTIMIZATION
# -------------------------------------------------
def tlbo_optimize(df, watermark_bits, possible_positions,
                  iter_max=20, pop_size=20, seed=123):

    watermark_len = len(watermark_bits)

    pop = initialize_population(pop_size, possible_positions, watermark_len, seed)

    def eval_sol(sol):
        positions = decode_solution(sol, possible_positions)
        return evaluate_solution_positions(df, positions, watermark_bits)['fitness']

    fitness = [eval_sol(sol) for sol in pop]

    best_idx = int(np.argmax(fitness))
    best = pop[best_idx]
    best_score = fitness[best_idx]

    for _ in range(iter_max):

        mean = np.mean(np.array(pop), axis=0)
        teacher = pop[np.argmax(fitness)]

        # ---------------- Teacher Phase ----------------
        new_pop = []
        for Xi in pop:
            Xi = np.array(Xi, dtype=float)
            teacher_vec = np.array(teacher, dtype=float)

            TF = 1 if random.random() < 0.5 else 2
            r = np.random.rand(watermark_len)

            Xnew = Xi + r * (teacher_vec - TF * mean)
            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)

            new_pop.append(list(Xnew))

        pop = new_pop

        # ---------------- Learner Phase ----------------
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

            if eval_sol(new_sol) > fitness[i]:
                pop[i] = new_sol
                fitness[i] = eval_sol(new_sol)

        # Update best
        cur_best_idx = int(np.argmax(fitness))
        if fitness[cur_best_idx] > best_score:
            best_score = fitness[cur_best_idx]
            best = pop[cur_best_idx]

    best_positions = decode_solution(best, possible_positions)

    return best_positions, best_score