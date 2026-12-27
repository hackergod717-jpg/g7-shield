#!/usr/bin/env python3
"""Terminal chat with the trained G7 Shield model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from model import CyberModel  # noqa: E402

if __name__ == "__main__":
    model = CyberModel(Path(__file__).parent / "model")
    print("🛡️ G7 Shield AI — اسألني عن الأمن السيبراني (اكتب خروج للإنهاء)")
    while True:
        try:
            question = input("أنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in {"خروج", "exit", "quit"}:
            break
        if not question:
            continue
        result = model.predict(question)
        print(f"[{result['title']} · ثقة {result['confidence']:.0%}]")
        print(result["answer"], "\n")
