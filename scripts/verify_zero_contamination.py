"""Verify WeightSpaceGym contains zero WeightSpaceBench V1.0 model IDs, prompts, or canary strings."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = [ROOT / "src", ROOT / "halo_configs", ROOT / "modal_app.py"]

FORBIDDEN_MARKERS = [
    "SmolLM2",
    "gpt2",
    "ViT-Tiny",
    "ConvNeXt-Atto",
    "wspb",
    "9ea9c53e" + "-b9fd-4fd4-8eb5-098bbff280ae",
]


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for target in SCAN_DIRS:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for p in target.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    files.append(p)
    return sorted(files)


def main() -> int:
    hits: list[str] = []
    for path in _iter_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        lower = text.lower()
        for marker in FORBIDDEN_MARKERS:
            if marker.lower() in lower:
                hits.append(f"{path.relative_to(ROOT)} matched {marker!r}")
    if hits:
        print("ZERO-CONTAMINATION CHECK FAILED:")
        for h in hits:
            print(" -", h)
        return 1
    print(f"OK: audited {len(_iter_files())} source/config files; zero WSB V1.0 contamination detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
