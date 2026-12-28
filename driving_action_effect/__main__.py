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
"single frame" sees the current gap, "three frames" also how it changed before.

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
    try:
        print(read_table(a.table, a.seconds, slowest=a.slowest, farthest=a.farthest, strongest=a.strongest))
    except (OSError, ValueError) as e:
        raise SystemExit(f"{a.table}: {e.strerror if isinstance(e, OSError) else e}")
    print("""
Effect of the acceleration on the gap that a regression finds in the data, divided by the true effect: 1 is correct, below 0 reversed.
"single frame" sees the current gap, "three frames" also how it changed before. If a value is reversed, a world model that sees the same
can learn a reversed effect. What this does not show: docs/guide.md, part 3""")


def read_table(table, seconds, **limits):
    with open(table, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"drive", "gap", "speed"} <= set(rows[0]):
        raise SystemExit("The table needs a header with the columns drive, gap and speed, and if possible car_ahead, separated by commas. "
                         + (f"Found: {', '.join(map(str, rows[0]))}" if rows else "It has no rows"))
    number = {c: np.array([float(r[c]) if r[c].strip() else np.nan for r in rows]) for c in ("gap", "speed")}
    ahead = [r["car_ahead"] for r in rows] if "car_ahead" in rows[0] else None
    drive = np.array([r["drive"] for r in rows])
    if "time" in rows[0]:
        steps = np.diff([float(r["time"]) for r in rows])[drive[1:] == drive[:-1]]
        if (steps <= 0).any():
            raise SystemExit("Sort the rows by time within each drive")
        apart = np.median(steps)
        if np.abs(apart - seconds) > 0.05 * seconds:
            raise SystemExit(f"The rows are {apart:g} s apart, not {seconds:g} s. " + ("Keep only one row every 0.5 s: the values depend on this time, and small errors "
                             "in the gap count much more over short steps" if apart < 0.3 else f"Give --seconds {apart:g}"))
    return check_table(number["gap"], number["speed"], drive, ahead, seconds, **limits)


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
q.add_argument("--slowest", type=float, default=3.0, help="leave out moments below this speed (m/s)")
q.add_argument("--farthest", type=float, default=60.0, help="leave out moments with a larger gap (m)")
q.add_argument("--strongest", type=float, default=5.0, help="leave out moments with a stronger acceleration (m/s^2)")
q.set_defaults(run=dataset)

if __name__ == "__main__":
    a = p.parse_args()
    a.run(a)
