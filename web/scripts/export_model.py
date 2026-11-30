from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
bundle = joblib.load(ROOT / "model" / "handshape.joblib")
pipeline = bundle["model"]
scaler = pipeline.named_steps["standardscaler"]
classifier = pipeline.named_steps["mlpclassifier"]

payload = {
    "labels": [str(label) for label in bundle["classes"]],
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "weights": [weights.tolist() for weights in classifier.coefs_],
    "biases": [biases.tolist() for biases in classifier.intercepts_],
}
output = ROOT / "web" / "public" / "handshape.json"
output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
print(f"Exported {len(payload['labels'])} classes to {output}")
