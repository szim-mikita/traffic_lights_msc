"""Regenerate every figure and table of the report.

Usage (from the repository root or anywhere):
    python report/scripts/make_all.py
Requires: numpy, pandas, matplotlib, scipy. No SUMO needed - inputs are in report/data.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
scripts = sorted(HERE.glob("fig*.py")) + [HERE / "make_tables.py"]
for script in scripts:
    print(f"== {script.name}")
    runpy.run_path(str(script), run_name="__main__")
