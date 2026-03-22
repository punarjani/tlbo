import math
import pandas as pd

# -----------------------------
# Embedding
# -----------------------------
def embed_bits_into_positions(df, positions, watermark_bits, float_epsilon_ratio=1e-3):
    new_df = df.copy(deep=True)
    metadata = []

    for (r, a), bit in zip(positions, watermark_bits):
        orig = new_df.at[r, a]
        metadata.append((r, a, orig))

        if float(orig).is_integer():
            v_int = int(orig)
            v_new = v_int - (v_int % 2) + int(bit)
            new_df.at[r, a] = v_new
        else:
            scale = max(abs(orig), 1.0)
            eps = scale * float_epsilon_ratio
            new_df.at[r, a] = orig + (eps if bit == 1 else -eps)

    return new_df, metadata

# -----------------------------
# Extraction
# -----------------------------
def extract_bits_from_positions(df, positions):
    bits = []

    for r, a in positions:
        val = df.at[r, a]

        if float(val).is_integer():
            bits.append(int(int(val) % 2))
        else:
            frac = val - math.floor(val)
            bits.append(1 if frac > 1e-6 else 0)

    return bits