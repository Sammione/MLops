from pathlib import Path
import joblib
import uuid
import json
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from registry import register_model
import numpy as np

def train_and_register(processed_dir: Path, models_dir: Path, n_estimators=100, random_state=42):
    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))

    models_dir.mkdir(parents=True, exist_ok=True)
    model_id = datetime.utcnow().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:8]
    model_path = models_dir / f"rf_model_{model_id}.joblib"
    joblib.dump(model, model_path)

    meta = {"model_path": str(model_path), "accuracy": acc}
    with open(models_dir / f"rf_model_{model_id}.json", "w") as f:
        json.dump(meta, f, indent=2)

    entry = register_model(str(model_path), metrics={"accuracy": acc}, description="RandomForest baseline")
    print(f"Trained model saved to {model_path}, accuracy={acc:.4f}")
    return {"model_path": str(model_path), "metrics": {"accuracy": acc}, "registry_entry": entry}

if __name__ == "__main__":
    train_and_register(Path("data/processed"), Path("models"))