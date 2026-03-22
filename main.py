# main.py

import os
import json
import numpy as np
import pandas as pd

from tlbo import tlbo_optimize, evaluate_solution_positions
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
# STEP 1: GENERATE DATASET (PPT Step 1)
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

# All possible embedding positions
possible_positions = [(int(r), a) for r in df.index for a in numeric_cols]

# -------------------------------------------------
# STEP 2: GENERATE WATERMARK
# -------------------------------------------------
print("🔹 Generating Watermark...")

watermark_bits = rng.randint(0, 2, size=WATERMARK_LEN).tolist()

pd.DataFrame(watermark_bits, columns=["bit"]).to_csv(
    os.path.join(BASE_OUT, "watermark_bits.csv"),
    index=False
)

# -------------------------------------------------
# STEP 3: TLBO OPTIMIZATION (PPT Core)
# -------------------------------------------------
print("\n🔹 Running TLBO Optimization...")

best_positions, best_score = tlbo_optimize(
    df,
    watermark_bits,
    possible_positions,
    iter_max=ITER_MAX,
    pop_size=POP_SIZE,
    seed=SEED
)

print(f"Best Fitness Score: {best_score}")

# Save positions
pd.DataFrame(best_positions, columns=["row", "attr"]).to_csv(
    os.path.join(BASE_OUT, "best_positions.csv"),
    index=False
)

# -------------------------------------------------
# STEP 4: EVALUATION (ATTACK-AWARE FITNESS)
# -------------------------------------------------
print("\n🔹 Evaluating Solution...")

metrics = evaluate_solution_positions(df, best_positions, watermark_bits)

# -------------------------------------------------
# STEP 5: EMBEDDING (PPT Step 3)
# -------------------------------------------------
print("\n🔹 Embedding Watermark...")

df_wm, _ = embed_bits_into_positions(df, best_positions, watermark_bits)

df_wm.to_csv(os.path.join(BASE_OUT, "data_watermarked.csv"), index=False)

# -------------------------------------------------
# STEP 6: EXTRACTION (NO ATTACK)
# -------------------------------------------------
print("\n🔹 Extracting (No Attack)...")

bits_clean = extract_bits_from_positions(df_wm, best_positions)
corr_clean = correlation_coefficient(watermark_bits, bits_clean)

# -------------------------------------------------
# STEP 7: APPLY ATTACKS (PPT Step 4)
# -------------------------------------------------
print("\n🔹 Applying Attacks...")

df_attacked, _ = simulate_deletion_attack(df_wm, 0.1)
df_attacked = simulate_insertion_attack(df_attacked, 0.1)
df_attacked = simulate_alteration_attack(df_attacked, 0.15)

df_attacked.to_csv(os.path.join(BASE_OUT, "data_attacked.csv"), index=False)

# -------------------------------------------------
# STEP 8: EXTRACTION AFTER ATTACK
# -------------------------------------------------
print("\n🔹 Extracting After Attack...")

bits_attacked = extract_bits_from_positions(df_attacked, best_positions)
corr_attacked = correlation_coefficient(watermark_bits, bits_attacked)

# -------------------------------------------------
# STEP 9: METRICS
# -------------------------------------------------
mse = compute_mse(df.values, df_wm.values)

results = {
    "fitness": metrics["fitness"],
    "robustness": metrics["robustness"],
    "distortion": metrics["distortion"],
    "mse": mse,
    "correlation_clean": corr_clean,
    "correlation_attacked": corr_attacked
}

# Save results
with open(os.path.join(BASE_OUT, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

# -------------------------------------------------
# FINAL OUTPUT
# -------------------------------------------------
print("\n🔹 FINAL RESULTS")
print(json.dumps(results, indent=2))

print("\n✅ PPT-ALIGNED PIPELINE COMPLETED SUCCESSFULLY")