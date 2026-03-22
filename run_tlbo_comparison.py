import os
import json
import numpy as np
import pandas as pd

from tlbo import tlbo_optimize, evaluate_solution_positions
from watermark import embed_bits_into_positions, extract_bits_from_positions
from attacks import simulate_deletion_attack, simulate_alteration_attack, simulate_insertion_attack
from utils import ensure_dir, compute_mse, correlation_coefficient

# -----------------------------
# CONFIG
# -----------------------------
BASE_OUT = "outputs"
ensure_dir(BASE_OUT)

ITER_MAX = 10
POP_SIZE = 12
SEED = 123
WATERMARK_LEN = 64

# -----------------------------
# DATASET
# -----------------------------
rng = np.random.RandomState(SEED)
df = pd.DataFrame({
    'age': rng.randint(17, 90, size=500),
    'income': rng.randint(10000, 90000, size=500),
    'hours': rng.randint(1, 99, size=500),
    'target': rng.randint(0, 2, size=500)
}).astype(float)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
possible_positions = [(int(r), a) for r in df.index for a in numeric_cols]

# -----------------------------
# WATERMARK
# -----------------------------
watermark_bits = rng.randint(0, 2, size=WATERMARK_LEN).tolist()

# -----------------------------
# RUN TLBO
# -----------------------------
print("\n🔹 Running TLBO")

best_positions, best_score = tlbo_optimize(
    df, watermark_bits, possible_positions,
    iter_max=ITER_MAX, pop_size=POP_SIZE, seed=SEED
)

metrics = evaluate_solution_positions(df, best_positions, watermark_bits)

# -----------------------------
# EMBEDDING
# -----------------------------
df_wm, _ = embed_bits_into_positions(df, best_positions, watermark_bits)

# -----------------------------
# BASELINE (NO ATTACK)
# -----------------------------
bits_clean = extract_bits_from_positions(df_wm, best_positions)
corr_clean = correlation_coefficient(watermark_bits, bits_clean)

# -----------------------------
# ATTACK PIPELINE
# -----------------------------
df_attacked, _ = simulate_deletion_attack(df_wm, 0.1)
df_attacked = simulate_insertion_attack(df_attacked, 0.1)
df_attacked = simulate_alteration_attack(df_attacked, 0.15)

bits_attacked = extract_bits_from_positions(df_attacked, best_positions)
corr_attacked = correlation_coefficient(watermark_bits, bits_attacked)

mse = compute_mse(df.values, df_wm.values)

# -----------------------------
# SAVE OUTPUTS
# -----------------------------
out_dir = os.path.join(BASE_OUT, "TLBO")
ensure_dir(out_dir)

df_wm.to_csv(os.path.join(out_dir, "data_watermarked.csv"), index=False)
pd.DataFrame(best_positions, columns=["row", "attr"]).to_csv(
    os.path.join(out_dir, "best_positions.csv"), index=False
)

with open(os.path.join(out_dir, "results.json"), "w") as f:
    json.dump({
        "metrics": metrics,
        "mse": mse,
        "correlation_clean": corr_clean,
        "correlation_attacked": corr_attacked
    }, f, indent=2)

# -----------------------------
# PRINT
# -----------------------------
print(json.dumps(metrics, indent=2))
print({
    "mse": mse,
    "correlation_clean": corr_clean,
    "correlation_attacked": corr_attacked
})

print("\n✅ BASELINE WITH ATTACK COMPLETED")