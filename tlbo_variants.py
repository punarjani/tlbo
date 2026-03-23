# tlbo_variants.py

import numpy as np
import random

from tlbo import evaluate_solution_positions


# -------------------------------------------------
# Common utilities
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


# =================================================
# 1. ITLBO (Improved TLBO)
# =================================================
def itlbo(df, watermark_bits, possible_positions,
          iter_max=20, pop_size=20):

    watermark_len = len(watermark_bits)
    pop = initialize_population(pop_size, possible_positions, watermark_len)

    def eval_sol(sol):
        pos = decode_solution(sol, possible_positions)
        return evaluate_solution_positions(df, pos, watermark_bits)['fitness']

    fitness = [eval_sol(sol) for sol in pop]

    best_idx = int(np.argmax(fitness))
    best = pop[best_idx]
    best_score = fitness[best_idx]

    for _ in range(iter_max):

        mean = np.mean(np.array(pop), axis=0)
        teacher = pop[np.argmax(fitness)]
        teacher_vec = np.array(teacher, dtype=float)

        TF = 1 + np.random.rand()

        new_pop = []

        for Xi in pop:
            Xi_vec = np.array(Xi, dtype=float)
            r = np.random.rand(watermark_len)

            Xnew = Xi_vec + r * (teacher_vec - TF * mean)
            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)

            new_pop.append(list(Xnew))

        pop = new_pop
        fitness = [eval_sol(sol) for sol in pop]

        current_best_idx = int(np.argmax(fitness))
        if fitness[current_best_idx] > best_score:
            best_score = fitness[current_best_idx]
            best = pop[current_best_idx]

    best_idx = int(np.argmax(fitness))
    return decode_solution(best, possible_positions), best_score


# =================================================
# 2. ATLBO (Adaptive TLBO)
# =================================================
def atlbo(df, watermark_bits, possible_positions,
          iter_max=20, pop_size=20):

    watermark_len = len(watermark_bits)
    pop = initialize_population(pop_size, possible_positions, watermark_len)

    def eval_sol(sol):
        pos = decode_solution(sol, possible_positions)
        return evaluate_solution_positions(df, pos, watermark_bits)['fitness']

    fitness = [eval_sol(sol) for sol in pop]

    for t in range(iter_max):

        mean = np.mean(np.array(pop), axis=0)
        var = np.var(fitness)

        teacher = pop[np.argmax(fitness)]
        teacher_vec = np.array(teacher, dtype=float)

        TF = 2 if var > 0.001 else 1

        r_max, r_min = 0.5, 0.1
        r_t = r_max - (t / iter_max) * (r_max - r_min)

        new_pop = []

        for Xi in pop:
            Xi_vec = np.array(Xi, dtype=float)
            r = r_t * np.random.rand(watermark_len)

            Xnew = Xi_vec + r * (teacher_vec - TF * mean)
            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)

            new_pop.append(list(Xnew))

        pop = new_pop
        fitness = [eval_sol(sol) for sol in pop]

    best_idx = int(np.argmax(fitness))
    return decode_solution(pop[best_idx], possible_positions), fitness[best_idx]


def htlbo(df, watermark_bits, possible_positions,
          iter_max=25, pop_size=20):

    watermark_len = len(watermark_bits)
    pop = initialize_population(pop_size, possible_positions, watermark_len)

    def eval_sol(sol):
        pos = decode_solution(sol, possible_positions)
        return evaluate_solution_positions(df, pos, watermark_bits)['fitness']

    fitness = [eval_sol(sol) for sol in pop]

    for t in range(iter_max):

        # -----------------------------
        # Teacher Phase (same as TLBO)
        # -----------------------------
        mean = np.mean(np.array(pop), axis=0)

        teacher_idx = int(np.argmax(fitness))
        teacher = pop[teacher_idx]
        teacher_vec = np.array(teacher, dtype=float)

        new_pop = []

        for Xi in pop:
            Xi_vec = np.array(Xi, dtype=float)

            r = np.random.rand(watermark_len)
            TF = 1 if random.random() < 0.5 else 2

            Xnew = Xi_vec + r * (teacher_vec - TF * mean)
            Xnew = np.clip(np.round(Xnew), 0, len(possible_positions)-1).astype(int)

            new_pop.append(list(Xnew))

        pop = new_pop

        # -----------------------------
        # Adaptive Mutation (STRONG 🔥)
        # -----------------------------
        pm = 0.4 * (1 - t / iter_max)   # high initially, reduces later

        for i in range(len(pop)):

            if i == teacher_idx:
                continue  # preserve best solution

            old_sol = pop[i].copy()
            old_fit = eval_sol(old_sol)

            if np.random.rand() < pm:

                k = np.random.randint(watermark_len)

                # 🔥 STRONG GUIDED MUTATION
                direction = teacher[k] - old_sol[k]

                if direction != 0:
                    step = int(np.sign(direction) * np.random.randint(1, 10))
                else:
                    step = np.random.randint(-3, 4)

                new_val = old_sol[k] + step
                new_val = np.clip(new_val, 0, len(possible_positions)-1)

                new_sol = old_sol.copy()
                new_sol[k] = int(new_val)

                new_fit = eval_sol(new_sol)

                # ✅ Accept only if better
                if new_fit > old_fit:
                    pop[i] = new_sol
                    fitness[i] = new_fit

        # Recompute full fitness
        fitness = [eval_sol(sol) for sol in pop]

    # -----------------------------
    # Final best solution
    # -----------------------------
    best_idx = int(np.argmax(fitness))
    return decode_solution(pop[best_idx], possible_positions), fitness[best_idx]