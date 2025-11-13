from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

def evaluate(model_path: Path, processed_dir: Path):
    model = joblib.load(model_path)
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    preds = model.predict(X_test)
    metrics = {"accuracy": float(accuracy_score(y_test, preds)),
               "precision": float(precision_score(y_test, preds)),
               "recall": float(recall_score(y_test, preds))}
    print(f"Evaluation metrics for {model_path}: {metrics}")
    return metrics