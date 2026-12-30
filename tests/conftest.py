"""Pytest configuration for DualPage independent adversarial test suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
EXP_DIR = ROOT / "experiments"

for p in (SRC_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
