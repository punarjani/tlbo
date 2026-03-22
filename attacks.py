import numpy as np, math, pandas as pd

# -----------------------------
# Deletion Attack
# -----------------------------
def simulate_deletion_attack(df, deletion_fraction=0.1, seed=123):
    rng = np.random.RandomState(seed)
    n = len(df)
    k = int(math.floor(n * deletion_fraction))
    drop_idx = rng.choice(df.index, size=k, replace=False)
    df2 = df.drop(index=drop_idx).reset_index(drop=True)
    return df2, set(drop_idx)

# -----------------------------
# Alteration Attack
# -----------------------------
def simulate_alteration_attack(df, fraction=0.1, magnitude_ratio=0.5, seed=123):
    rng = np.random.RandomState(seed)
    df2 = df.copy(deep=True)
    n = len(df)
    k = int(math.floor(n * fraction))

    idxs = rng.choice(df.index, size=k, replace=False)
    numeric_cols = df2.select_dtypes(include=[np.number]).columns.tolist()

    for i in idxs:
        for c in numeric_cols:
            val = float(df2.at[i, c])
            df2.at[i, c] = val * (1 + magnitude_ratio * rng.randn())

    return df2

# -----------------------------
# Insertion Attack
# -----------------------------
def simulate_insertion_attack(df, insertion_fraction=0.1, seed=123):
    rng = np.random.RandomState(seed)
    n = len(df)
    k = int(math.floor(n * insertion_fraction))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    new_rows = []

    for _ in range(k):
        r = {}
        for c in numeric_cols:
            existing = df[c]
            r[c] = float(existing.sample(1, random_state=rng.randint(0, 100000)).values[0])
        new_rows.append(r)

    df2 = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    return df2