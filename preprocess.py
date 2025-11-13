from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess(raw_path: Path, out_dir: Path, test_size=0.2, random_state=42):
    df = pd.read_csv(raw_path)
    X = df[["X1","X2"]].values
    y = df["y"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_train.npy", X_train_s)
    np.save(out_dir / "X_test.npy", X_test_s)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_test.npy", y_test)
    joblib.dump(scaler, out_dir / "scaler.joblib")
    print(f"Preprocessed data saved to {out_dir}")
    return out_dir

if __name__ == "__main__":
    preprocess(Path("data/raw/data.csv"), Path("data/processed"))