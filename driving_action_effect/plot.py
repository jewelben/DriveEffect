"""One figure: the imagined change against the true change of every changed action."""
import numpy as np

INK, WRONG, CORRECT, OPEN = "#1f2937", "#9b1c31", "#1f5fa8", "#5f6875"  # the colors of the paper


def sign_color(effect):
    """Red for the wrong sign, blue for the correct one, gray without a clear sign or if the result is not interpreted."""
    low, high = effect.interval
    if effect.verdict.startswith("not interpreted") or not (low > 0 or high < 0):
        return OPEN
    return CORRECT if low > 0 else WRONG


def plot(results, path=None, quantity="gap", unit="m", step_seconds=0.5):
    """Draw the results of evaluate or evaluate_images ({steps: Effect}), or a single Effect. Needs matplotlib. Returns the figure.

    Points: single pairs of moment and action, at most 4,000 of them. Dashed: the true effect. Solid: the effect of the model, whose slope is the action-effect ratio.
    It is red for the wrong sign, blue for the correct one, and gray if the interval includes zero or the result is not interpreted, as in the paper.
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
        ax.axhline(0, color="#d9dde3", lw=0.8, zorder=0)
        ax.axvline(0, color="#d9dde3", lw=0.8, zorder=0)
        ax.scatter(true[some], imagined[some], s=5, color="#9aa3b0", alpha=0.35, linewidths=0, rasterized=True)
        ends = np.array([true.min(), true.max()])
        ax.plot(ends, ends, color=INK, lw=1.4, ls=(0, (4, 2)), label="true effect")
        ax.plot(ends, effect.ratio * ends, color=sign_color(effect), lw=2, label=f"model, AER {effect.ratio:.2f}".replace("-", "−"))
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
