"""Export the trained CIFAR-10 CNN state_dict to weights.json for browser inference.
Run from the folder containing trained_net.pth:
    python export_weights.py
"""
import json
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT = BASE_DIR / "trained_net.pth"
OUTPUT = BASE_DIR / "weights.json"

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Could not find {CHECKPOINT.resolve()}")

state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
# Supports either a plain state_dict or a common wrapper dictionary.
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]

required = [
    "con1.weight", "con1.bias", "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var",
    "con2.weight", "con2.bias", "bn2.weight", "bn2.bias", "bn2.running_mean", "bn2.running_var",
    "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias", "fc4.weight", "fc4.bias",
]
missing = [key for key in required if key not in state]
if missing:
    raise KeyError("Checkpoint is missing keys: " + ", ".join(missing))

mapping = {
    "conv1": ["con1.weight", "con1.bias"],
    "bn1": ["bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var"],
    "conv2": ["con2.weight", "con2.bias"],
    "bn2": ["bn2.weight", "bn2.bias", "bn2.running_mean", "bn2.running_var"],
    "fc1": ["fc1.weight", "fc1.bias"],
    "fc2": ["fc2.weight", "fc2.bias"],
    "fc3": ["fc3.weight", "fc3.bias"],
    "fc4": ["fc4.weight", "fc4.bias"],
}
export = {}
for group, keys in mapping.items():
    export[group] = {}
    for key in keys:
        short = key.split(".")[-1]
        export[group][short] = state[key].detach().cpu().float().tolist()

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(export, f, separators=(",", ":"))
print(f"Exported model parameters to {OUTPUT.resolve()} ({OUTPUT.stat().st_size / 1024:.1f} KB)")
