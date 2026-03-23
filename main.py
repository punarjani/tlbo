# main.py

import os
import json
import numpy as np
import pandas as pd

from tlbo import tlbo_optimize, evaluate_solution_positions
from tlbo_variants import itlbo, atlbo, htlbo
from watermark import embed_bits_into_positions, extract_bits_from_positions
from attacks import (
    simulate_deletion_attack,
    simulate_alteration_attack,
    simulate_insertion_attack
)
from utils import ensure_dir, compute_mse, correlation_coefficient

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
BASE_OUT = "outputs"
ensure_dir(BASE_OUT)

ITER_MAX = 10
POP_SIZE = 12
SEED = 123
WATERMARK_LEN = 64

# -------------------------------------------------
# STEP 1: DATASET (COMMON FOR ALL)
# -------------------------------------------------
print("\n🔹 Generating Dataset...")

rng = np.random.RandomState(SEED)

df = pd.DataFrame({
    'age': rng.randint(17, 90, size=500),
    'income': rng.randint(10000, 90000, size=500),
    'hours': rng.randint(1, 99, size=500),
    'target': rng.randint(0, 2, size=500)
}).astype(float)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
possible_positions = [(int(r), a) for r in df.index for a in numeric_cols]

# -------------------------------------------------
# STEP 2: WATERMARK (COMMON)
# -------------------------------------------------
print("🔹 Generating Watermark...")

watermark_bits = rng.randint(0, 2, size=WATERMARK_LEN).tolist()

pd.DataFrame(watermark_bits, columns=["bit"]).to_csv(
    os.path.join(BASE_OUT, "watermark_bits.csv"),
    index=False
)

# -------------------------------------------------
# ALGORITHMS
# -------------------------------------------------
ALGORITHMS = {
    "TLBO": lambda: tlbo_optimize(df, watermark_bits, possible_positions,
                                 ITER_MAX, POP_SIZE, SEED),

    "ITLBO": lambda: itlbo(df, watermark_bits, possible_positions,
                          ITER_MAX, POP_SIZE),

    "ATLBO": lambda: atlbo(df, watermark_bits, possible_positions,
                          ITER_MAX, POP_SIZE),

    "HTLBO": lambda: htlbo(df, watermark_bits, possible_positions,
                          ITER_MAX, POP_SIZE)
}

results_all = []

# -------------------------------------------------
# MAIN LOOP
# -------------------------------------------------
for name, algo in ALGORITHMS.items():

    print(f"\n🔹 Running {name}...")

    best_positions, best_score = algo()

    # -----------------------------
    # Evaluate fitness (PPT)
    # -----------------------------
    metrics = evaluate_solution_positions(df, best_positions, watermark_bits)

    # -----------------------------
    # Embedding
    # -----------------------------
    df_wm, _ = embed_bits_into_positions(df, best_positions, watermark_bits)

    # -----------------------------
    # Clean extraction
    # -----------------------------
    bits_clean = extract_bits_from_positions(df_wm, best_positions)
    corr_clean = correlation_coefficient(watermark_bits, bits_clean)

    # -----------------------------
    # Attack pipeline
    # -----------------------------
    df_attacked, _ = simulate_deletion_attack(df_wm, 0.1)
    df_attacked = simulate_insertion_attack(df_attacked, 0.1)
    df_attacked = simulate_alteration_attack(df_attacked, 0.15)

    bits_attacked = extract_bits_from_positions(df_attacked, best_positions)
    corr_attacked = correlation_coefficient(watermark_bits, bits_attacked)

    # -----------------------------
    # MSE
    # -----------------------------
    mse = compute_mse(df.values, df_wm.values)

    # -----------------------------
    # Store results
    # -----------------------------
    result = {
        "method": name,
        "fitness": metrics["fitness"],
        "robustness": metrics["robustness"],
        "distortion": metrics["distortion"],
        "mse": mse,
        "corr_clean": corr_clean,
        "corr_attacked": corr_attacked
    }

    results_all.append(result)

    print(result)

# -------------------------------------------------
# SAVE RESULTS
# -------------------------------------------------
df_results = pd.DataFrame(results_all)
df_results.to_csv(os.path.join(BASE_OUT, "comparison_results.csv"), index=False)

with open(os.path.join(BASE_OUT, "comparison_results.json"), "w") as f:
    json.dump(results_all, f, indent=2)

# -------------------------------------------------
# FINAL DISPLAY
# -------------------------------------------------
print("\n🔹 FINAL COMPARISON TABLE")
print(df_results)

print("\n✅ ALL ALGORITHMS COMPLETED SUCCESSFULLY")