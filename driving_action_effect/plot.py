"""One figure: the imagined change against the true change of every changed action."""
import numpy as np


def plot(results, path=None, quantity="gap", unit="m", step_seconds=0.5):
    """Draw the results of evaluate or evaluate_images ({steps: Effect}), or a single Effect. Needs matplotlib. Returns the figure.

    Gray: single pairs of moment and action, at most 4,000 of them. Dashed: a correct model. Red: the measured effect, whose slope is the action-effect ratio.
    path: also write the figure there. The title gives the time after the change, steps * step_seconds.
    """
    try:
        from matplotlib.figure import Figure
    except ImportError as e:
        raise ImportError('The figure needs matplotlib: pip install "driving-action-effect[plot] @ git+https://github.com/jewelben/driving-action-effect"') from e
    results = results if isinstance(results, dict) else {None: results}
    if any(e.points is None for e in results.values()):
        raise ValueError("Results from a file have no points. Draw the figure from the result of evaluate itself")
    figure = Figure(figsize=(3.4 * len(results), 3.3), layout="constrained")
    for ax, (steps, effect) in zip(np.atleast_1d(figure.subplots(1, len(results))), results.items()):
        true, imagined = effect.points
        some = np.random.default_rng(0).permutation(len(true))[:4000]
        ax.axhline(0, color="#d9dde5", lw=0.8, zorder=0)
        ax.axvline(0, color="#d9dde5", lw=0.8, zorder=0)
        ax.scatter(true[some], imagined[some], s=5, color="#8b95a8", alpha=0.35, linewidths=0, rasterized=True)
        ends = np.array([true.min(), true.max()])
        ax.plot(ends, ends, color="#1a1f29", lw=1.4, ls=(0, (4, 2)), label="correct")
        ax.plot(ends, effect.ratio * ends, color="#e03131", lw=2, label=f"model, AER {effect.ratio:.2f}".replace("-", "−"))
        low, high = np.percentile(imagined, [0.5, 99.5])  # a few far points must not hide the rest
        low, high = min(low, ends[0], *(effect.ratio * ends)), max(high, ends[1], *(effect.ratio * ends))
        ax.set_ylim(low - 0.05 * (high - low), high + 0.05 * (high - low))
        ax.set_xlabel(f"true change of the {quantity} ({unit})")
        ax.set_ylabel(f"imagined change ({unit})")
        title = "" if steps is None else f"after {steps * step_seconds:g} s"
        if effect.verdict.startswith("not interpreted"):
            title += (": " if title else "") + "not interpreted"
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="best")
        ax.spines[["top", "right"]].set_visible(False)
    if path is not None:
        figure.savefig(path, dpi=200)
    return figure
