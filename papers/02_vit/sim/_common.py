"""Shared paths for the 02_vit MuJoCo sim test."""
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]        # papers/02_vit
ROOT = PAPER.parents[1]                            # repo root
PAPERS = ROOT / "papers"
SCENES = ROOT / "assets" / "scenes"
OUT = ROOT / "outputs" / "02_vit"
OUT.mkdir(parents=True, exist_ok=True)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
