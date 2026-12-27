"""Command line: python -m driving_action_effect demo | examples | dataset drives.csv"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import REFERENCE, check_table, evaluate, evaluate_images, plot, save
from .simulator import REFERENCE_IMAGES


def demo(a):
    here = Path(__file__).parent
    for name, about in (("expert", "Drives of an expert, who brakes when the gap to the car ahead closes"),
                        ("noise", "The same expert, with strong noise added to the actions while driving")):
        print(f"{about}:\n{read_table(here / f'demo-{name}.csv', 0.5)}\n")
    print("""Effect of the acceleration on the gap that a regression finds in the data, divided by the true effect: 1 is correct, below 0 reversed.
"one image" sees the current gap, "three images" also how it changed before.

This is a regression, not a world model. To test trained world models:  python -m driving_action_effect examples
Your own drives:  python -m driving_action_effect dataset drives.csv""")


def examples(a):
    from .example import example_model
    for name in a.name or REFERENCE:
        print(name)
        model = example_model(name, a.data, a.device)
        if name in REFERENCE_IMAGES:
            results = evaluate_images(model.generate, data=a.data, states=a.states, batch=20)
        else:
            results = evaluate(model, data=a.data, states=a.states)
        for steps, effect in results.items():
            print(f"  after {steps * 0.5} s: {effect}", flush=True)
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            save(results, a.save / f"{name}.json", model=name, states=a.states)
            plot(results, a.save / f"{name}.png")


def dataset(a):
    print(read_table(a.table, a.seconds))


def read_table(table, seconds):
    with open(table, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"drive", "gap", "speed"} <= set(rows[0]):
        raise SystemExit("The table needs a header with the columns drive, gap and speed, and if possible car_ahead")
    number = {c: np.array([float(r[c]) if r[c].strip() else np.nan for r in rows]) for c in ("gap", "speed")}
    ahead = [r["car_ahead"] for r in rows] if "car_ahead" in rows[0] else None
    drive = np.array([r["drive"] for r in rows])
    if "time" in rows[0]:
        steps = np.diff([float(r["time"]) for r in rows])[drive[1:] == drive[:-1]]
        if np.abs(np.median(steps) - seconds) > 0.05 * seconds:
            raise SystemExit(f"The rows are {np.median(steps):g} s apart, not {seconds:g} s. Give --seconds {np.median(steps):g}")
    return check_table(number["gap"], number["speed"], drive, ahead, seconds)


p = argparse.ArgumentParser(prog="python -m driving_action_effect", description="Does a driving world model learn the correct effect of an action?")
sub = p.add_subparsers(required=True)
q = sub.add_parser("demo", help="see the effect in two small tables of drives, without a download")
q.set_defaults(run=demo)
q = sub.add_parser("examples", help="test the example models in the simulator")
q.add_argument("name", nargs="*", choices=[*REFERENCE, *REFERENCE_IMAGES, []],
               help="default: the four that predict latents. Those that generate images (image-...) need a GPU: --device cuda")
q.add_argument("--data", help="folder with the data (default: ACTION_EFFECT_DATA or ./data, otherwise downloaded: 274 MB, and at most 72 MB for each model)")
q.add_argument("--states", type=int, default=300, help="fewer test states for a quick look")
q.add_argument("--device", default="cpu")
q.add_argument("--save", type=Path, metavar="FOLDER", help="also write the results as JSON and a figure (needs matplotlib)")
q.set_defaults(run=examples)
q = sub.add_parser("dataset", help="check a table of drives before training")
q.add_argument("table", help="CSV with the columns drive, gap (m, empty without a car ahead), speed (m/s) and if possible car_ahead and time (s), one row per step")
q.add_argument("--seconds", type=float, default=0.5, help="time between two rows")
q.set_defaults(run=dataset)

if __name__ == "__main__":
    a = p.parse_args()
    a.run(a)
