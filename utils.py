import random, numpy as np, os

SEED = 123
random.seed(SEED)
np.random.seed(SEED)

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

# -----------------------------
# Metrics
# -----------------------------
def compute_mse(original_db, watermarked_db):
    return np.mean((original_db - watermarked_db) ** 2)

def correlation_coefficient(original, extracted):
    original = np.array(original)
    extracted = np.array(extracted)
    return float(np.corrcoef(original, extracted)[0, 1])