from pathlib import Path
import joblib
import numpy as np
from registry import list_models

def get_latest_model_path():
    reg = list_models()
    if not reg:
        raise RuntimeError("No models in registry")
    return Path(reg[-1]["model_path"])

def predict(features):
    model_path = get_latest_model_path()
    model = joblib.load(model_path)
    arr = np.array(features).reshape(1, -1)
    pred = int(model.predict(arr)[0])
    print(f"Using model {model_path}, prediction={pred}")
    return pred