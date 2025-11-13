from pathlib import Path
import numpy as np
import pandas as pd

def generate_synthetic_data(path: Path, n=1000, random_state=42):
    rng = np.random.RandomState(random_state)
    X1 = rng.normal(loc=0, scale=1, size=n)
    X2 = rng.normal(loc=3, scale=2, size=n)
    noise = rng.normal(0, 1, size=n)
    y = ((X1 + 0.3 * X2 + 0.5 * (X1*X2) + noise) > 3).astype(int)
    df = pd.DataFrame({"X1": X1, "X2": X2, "y": y})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Generated data at {path} (n={n})")
    return df

if __name__ == "__main__":
    generate_synthetic_data(Path("data/raw/data.csv"))