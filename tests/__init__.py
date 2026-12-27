"""The tests import the code by its flat module names, so this puts the code folders on the path.

Run them from the root of the repository: `python -m unittest`, or one file with `python -m unittest tests.test_e14`.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "gsm8k", "tests")]
