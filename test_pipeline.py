import subprocess, sys, json
from pathlib import Path

def test_end_to_end():
    subprocess.run([sys.executable, "src/pipeline.py"], check=True)
    reg = Path("models/registry.json")
    assert reg.exists()
    data = json.loads(reg.read_text())
    assert len(data) >= 1