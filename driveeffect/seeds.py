"""Keep the results of trained models, and combine models that were trained with different seeds."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .measure import Effect, judged

# Means over the seeds and half widths of the 95% intervals, after one and five steps, from the paper.
PAPER = {  # training data, what the model sees, what it predicts
    ("expert", "single frame", "latents"): {"seeds": 8, 1: (-14.2, 3.1), 5: (-2.40, 0.37)},
    ("expert", "three frames", "latents"): {"seeds": 5, 1: (-10.3, 1.5), 5: (-2.24, 0.26)},
    ("expert", "three frames + actions", "latents"): {"seeds": 5, 1: (-13.6, 2.2), 5: (-2.49, 0.33)},
    ("expert with noise", "single frame", "latents"): {"seeds": 8, 1: (-0.17, 0.05), 5: (-0.03, 0.01)},
    ("expert with noise", "three frames", "latents"): {"seeds": 5, 1: (0.37, 0.13), 5: (0.17, 0.03)},
    ("expert with noise", "three frames + actions", "latents"): {"seeds": 5, 1: (0.58, 0.13), 5: (0.62, 0.04)},
    ("expert", "single frame", "images"): {"seeds": 5, 1: (-17.5, 1.2), 5: (-2.99, 0.21)},
    ("expert", "three frames", "images"): {"seeds": 5, 1: (0.83, 0.11), 5: (0.68, 0.08)},
    ("expert", "three frames + actions", "images"): {"seeds": 5, 1: (0.87, 0.16), 5: (0.83, 0.12)},
    ("expert with noise", "single frame", "images"): {"seeds": 5, 1: (-0.08, 0.03), 5: (-0.02, 0.01)},
    ("expert with noise", "three frames", "images"): {"seeds": 5, 1: (0.99, 0.02), 5: (0.78, 0.02)},
    ("expert with noise", "three frames + actions", "images"): {"seeds": 5, 1: (1.05, 0.01), 5: (1.01, 0.00)},
}
STATES = 300  # test states of the standard test
KEPT = ("ratio", "interval", "correct_sign", "ceiling", "lowest_ceiling", "pairs", "drives", "measurable", "states")


def save(results, path, **about):
    """Write the results of evaluate or evaluate_images as JSON. about: anything that describes the model, e.g. seed=1, trained_on="noise".

    The versions of the tool, and of the data that it downloads, are written as well."""
    from . import __version__
    from .simulator import DATA_VERSION
    effects = {str(k): {n: getattr(e, n) for n in KEPT} | {"verdict": e.verdict} for k, e in results.items()}
    text = json.dumps({"driveeffect": __version__, "data": DATA_VERSION, "about": about, "effects": effects}, indent=1)
    Path(path).write_text(text + "\n", encoding="utf-8")


def load(path):
    """Results written by save: {steps: Effect}, without the points of the figure."""
    effects = json.loads(Path(path).read_text(encoding="utf-8"))["effects"]
    return {int(k) if k.isdigit() else k: Effect(**{n: tuple(v) if n == "interval" else v for n, v in e.items() if n in KEPT}) for k, e in effects.items()}


@dataclass(frozen=True)
class Seeds:
    """Mean of the action-effect ratio over models that differ only in the seed, with a 95% t interval over the models."""
    mean: float
    interval: tuple
    values: tuple
    ceiling: float | None  # means over the models
    lowest_ceiling: float
    measurable: float | None
    states: int | None = None  # the smallest number of test states among the models

    @property
    def verdict(self):
        return judged(self.mean, self.interval, self.ceiling, self.lowest_ceiling, self.measurable)

    def __str__(self):
        ceiling = "" if self.ceiling is None else f", ceiling {self.ceiling:.2f}"
        return f"AER {self.mean:.2f} [{self.interval[0]:.2f}, {self.interval[1]:.2f}] over {len(self.values)} seeds{ceiling}: {self.verdict}"


def over_seeds(results):
    """{steps: Seeds} from the results of several models, each the dictionary of evaluate or the path of a file written by save.

    The models must differ only in the seed of their training. The interval of a single result covers the test drives of that one model. This one
    covers what another training run would change, which is usually more, and is the one to report for a method.
    """
    from scipy import stats
    if isinstance(results, (dict, str, Path)):
        raise TypeError("Give a list with the results of several models, one for each seed")
    results = [r if isinstance(r, dict) else load(r) for r in results]
    if len(results) < 2:
        raise ValueError("An interval over seeds needs at least two models, better three or more")
    if len({tuple(sorted(r, key=str)) for r in results}) > 1:
        raise ValueError(f"The results have different steps: {[list(r) for r in results]}")
    out = {}
    for steps in results[0]:
        effects = [r[steps] for r in results]
        x = np.array([e.ratio for e in effects])
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5

        def mean(name):
            values = [getattr(e, name) for e in effects]
            return None if None in values else float(np.mean(values))
        out[steps] = Seeds(float(x.mean()), (float(x.mean() - half), float(x.mean() + half)), tuple(x.tolist()), mean("ceiling"), effects[0].lowest_ceiling, mean("measurable"),
                           min((e.states for e in effects if e.states is not None), default=None))
    return out


def compare_with_paper(results, name="yours", images=""):
    """Markdown table with your method next to the models of the paper. Only for models trained and tested on our images.

    results: a list as for over_seeds. name: your method and its training data. images: what it sees, e.g. "three frames".
    """
    mine = over_seeds(results)

    def cell(value):
        digits = 1 if value is not None and abs(value[0]) >= 10 else 2  # as in the paper
        return "–" if value is None else f"{value[0]:+.{digits}f} ± {value[1]:.{digits}f}".replace("-", "−")
    rows = [f"| {data} (paper, predicts {what}) | {seen} | {r['seeds']} | {cell(r[1])} | {cell(r[5])} |" for (data, seen, what), r in PAPER.items()]
    own = [cell((s.mean, s.interval[1] - s.mean) if (s := mine.get(k)) else None) + ("" if s is None or not s.verdict.startswith("not interpreted") else " (not interpreted)")
           for k in (1, 5)]
    first = next(iter(mine.values()))
    count = len(first.values)
    if first.states is not None and first.states < STATES:
        name += f" (quick look, {first.states} of {STATES} test states)"
    return "\n".join(["| Model | Input | Seeds | After 0.5 s | After 2.5 s |", "|---|---|---|---|---|", *rows, f"| **{name}** | {images} | {count} | {own[0]} | {own[1]} |"])
