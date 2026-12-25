"""Command line: python -m action_effect examples | python -m action_effect dataset drives.csv"""
import argparse
import csv

import numpy as np

from . import REFERENCE, check_table, evaluate


def examples(a):
    from .example import example_model
    for name in a.name or REFERENCE:
        print(name)
        for steps, effect in evaluate(example_model(name, a.data, a.device), data=a.data, states=a.states).items():
            print(f"  after {steps * 0.5} s: {effect}", flush=True)


def dataset(a):
    with open(a.table, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"drive", "gap", "speed"} <= set(rows[0]):
        raise SystemExit("The table needs a header with the columns drive, gap and speed, and if possible car_ahead")
    number = {c: np.array([float(r[c]) if r[c].strip() else np.nan for r in rows]) for c in ("gap", "speed")}
    ahead = [r["car_ahead"] for r in rows] if "car_ahead" in rows[0] else None
    drive = np.array([r["drive"] for r in rows])
    if "time" in rows[0]:
        steps = np.diff([float(r["time"]) for r in rows])[drive[1:] == drive[:-1]]
        if np.abs(np.median(steps) - a.seconds) > 0.05 * a.seconds:
            raise SystemExit(f"The rows are {np.median(steps):g} s apart, not {a.seconds:g} s. Give --seconds {np.median(steps):g}")
    print(check_table(number["gap"], number["speed"], drive, ahead, a.seconds))


p = argparse.ArgumentParser(prog="python -m action_effect", description="Does a world model learn the correct effect of an action?")
sub = p.add_subparsers(required=True)
q = sub.add_parser("examples", help="test the example models in the simulator")
q.add_argument("name", nargs="*", choices=[*REFERENCE, []], help="default: all four")
q.add_argument("--data", help="folder with the downloaded data (default: ACTION_EFFECT_DATA, or ./data)")
q.add_argument("--states", type=int, default=300, help="fewer test states for a quick look")
q.add_argument("--device", default="cpu")
q.set_defaults(run=examples)
q = sub.add_parser("dataset", help="check a table of drives before training")
q.add_argument("table", help="CSV with the columns drive, gap (m, empty without a car ahead), speed (m/s) and if possible car_ahead and time (s), one row per step")
q.add_argument("--seconds", type=float, default=0.5, help="time between two rows")
q.set_defaults(run=dataset)

if __name__ == "__main__":
    a = p.parse_args()
    a.run(a)
