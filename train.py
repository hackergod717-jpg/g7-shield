#!/usr/bin/env python3
"""Train G7 Shield AI from data/knowledge.json into model/."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from model import train_model  # noqa: E402

if __name__ == "__main__":
    root = Path(__file__).parent
    metrics = train_model(root / "data" / "knowledge.json", root / "model")
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
