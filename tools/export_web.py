#!/usr/bin/env python3
"""Export the trained model to docs/model.json for the static web app.

Theta is quantized to uint8 (verified: identical predictions on the
hand-written examples) and base64-encoded so the whole export is a
single UTF-8 JSON file the browser can fetch. Inference then runs
entirely on the visitor's device; no server is needed.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import CyberModel  # noqa: E402

if __name__ == "__main__":
    model = CyberModel(ROOT / "model")
    theta = model.classifier.theta
    lo, hi = float(theta.min()), float(theta.max())
    quantized = np.round((theta - lo) / (hi - lo) * 255).astype(np.uint8)
    payload = {
        "version": "0.1.0",
        "classes": int(theta.shape[0]),
        "features": int(theta.shape[1]),
        "theta_min": lo,
        "theta_max": hi,
        "theta_b64": base64.b64encode(quantized.tobytes()).decode("ascii"),
        "idf": [round(float(v), 5) for v in model.vectorizer.idf],
        "vocab": model.vectorizer.vocab,
        "labels": model.labels,
    }
    out = ROOT / "docs" / "model.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
