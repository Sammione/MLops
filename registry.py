from pathlib import Path
import json
from datetime import datetime

REGISTRY_PATH = Path("models/registry.json")

def _load_registry():
    if not REGISTRY_PATH.exists():
        return []
    with open(REGISTRY_PATH, "r") as f:
        return json.load(f)

def _save_registry(reg):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(reg, f, indent=2)

def register_model(model_path: str, metrics: dict, description: str = "") -> dict:
    reg = _load_registry()
    entry = {
        "id": len(reg) + 1,
        "model_path": model_path,
        "metrics": metrics,
        "description": description,
        "created_at": datetime.utcnow().isoformat() + "Z"
    }
    reg.append(entry)
    _save_registry(reg)
    print(f"Model registered: {entry['id']} -> {model_path}")
    return entry

def list_models():
    return _load_registry()