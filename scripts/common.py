"""Shared paths and helpers for the scripts in this folder."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from model import (P, PC, make_stream, simulate, uniform_schedule,  # noqa: E402,F401
                   oracle_schedule, matched)


def load(name):
    return json.load(open(RESULTS / name))


def save(obj, name, indent=1):
    json.dump(obj, open(RESULTS / name, "w"), indent=indent)


# Six environments used for the budget-transfer tests (test seed 202).
ENVS = {
    "abrupt (as tuned)": dict(kind="abrupt", P=PC),
    "gradual drift": dict(kind="gradual", P=PC),
    "mixed": dict(kind="mixed", P=PC),
    "noisier outcomes (2x sd)": dict(kind="abrupt", P=dict(PC, sigma=1.0)),
    "quieter outcomes (0.5x sd)": dict(kind="abrupt", P=dict(PC, sigma=0.25)),
    "changes 4x as often": dict(kind="abrupt", P=PC, seg=250),
}
