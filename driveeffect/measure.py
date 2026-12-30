"""The action-effect ratio (AER): the effect of an action that a world model imagines, divided by the true effect."""
import warnings
from dataclasses import dataclass, field

import numpy as np

RESAMPLES = 2000
LOWEST_CEILING = {1: 0.5, 5: 0.7}  # the limits of the paper, by number of steps
SMALL = 0.1  # below this size, the words say that the effect is close to zero


def array(x, dtype=None):
    """NumPy array of anything like an array, also of a PyTorch tensor that has gradients, lies on a GPU or uses bfloat16."""
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        x = x.float() if str(x.dtype) == "torch.bfloat16" else x  # NumPy does not know this type
    return np.asarray(x, dtype)


def sign(value, interval):
    low, high = interval
    text = "reversed" if high < 0 else "correct sign" if low > 0 else "no clear sign"
    return text + ", but close to zero" if abs(value) < SMALL and text != "no clear sign" else text


def judged(value, interval, ceiling, lowest_ceiling, measurable):
    """What an effect with this interval means, in words."""
    if measurable is not None and measurable < 0.9:
        return f"not interpreted: the gap was found for only {measurable:.0%} of the changed actions (at least 90% needed)"
    if ceiling is not None and ceiling < lowest_ceiling:
        return f"not interpreted: only {ceiling:.2f} of the true effect can be read from real later images (at least {lowest_ceiling} needed)"
    text = sign(value, interval)
    return text if ceiling is not None else text + " (not checked against real later images)"


@dataclass(frozen=True)
class Effect:
    """ratio is 1 for a correct model, 0 for a model that learns no effect on average, and negative for a reversed effect."""
    ratio: float
    interval: tuple          # 95%, over drives
    correct_sign: float      # share of the changed actions for which the imagined change has the sign of the true one
    ceiling: float | None    # the same measure for real later images: the best value that can be read
    lowest_ceiling: float
    pairs: int
    drives: int
    measurable: float | None = None  # share of the pairs in which the gap was found, only for generated images
    states: int | None = None       # number of test states, from evaluate and evaluate_images. Results are reported with all 300
    points: tuple | None = field(default=None, repr=False, compare=False)  # (true changes, imagined changes), for the figure

    @property
    def readable(self):
        """Whether the quantity can be read well enough from real later images. None if they were not given."""
        return None if self.ceiling is None else self.ceiling >= self.lowest_ceiling

    @property
    def verdict(self):
        return judged(self.ratio, self.interval, self.ceiling, self.lowest_ceiling, self.measurable)

    def __str__(self):
        ceiling = "" if self.ceiling is None else f", ceiling {self.ceiling:.2f}"
        return f"AER {self.ratio:.2f} [{self.interval[0]:.2f}, {self.interval[1]:.2f}]{ceiling}: {self.verdict}"


def resampled(numerator, denominator, group, seed=0):
    """95% interval of sum(numerator) / sum(denominator) when whole groups are drawn with replacement."""
    k = group.max() + 1
    top, bottom = np.bincount(group, numerator, k), np.bincount(group, denominator, k)
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=RESAMPLES)
    low, high = np.percentile((draws @ top) / (draws @ bottom), [2.5, 97.5])
    return float(low), float(high)


def action_effect_ratio(true, imagined, real=None, drive=None, steps=1, lowest_ceiling=None):
    """Compare imagined with true changes. All arrays have the same shape; entries whose true change is NaN are left out.

    true      change of a quantity (e.g. the gap to the car ahead) that a changed action causes, relative to the original action.
              One number if it is the same everywhere
    imagined  the change that the world model predicts for the same action, read from its imagined latents or images
    real      the change read in the same way from the real images after the changed action. It shows how well the quantity can be
              read at all, so without it a result near zero may only mean that the reading is poor
    drive     which drive each entry comes from (any labels). The interval draws whole drives, since moments of one drive are alike.
              Without it, every entry of the first axis counts as its own drive
    steps     how often the model continued from its own prediction, only used to choose the lowest ceiling: 0.5 for a single prediction (1)
              and 0.7 for more. A model with 10 images per second needs steps=5 for 0.5 s
              Give lowest_ceiling to set your own limit

    Both changes are "after the changed action" minus "after the original action". The other way round turns the sign.

    The effect is the slope of the imagined on the true change through the origin, so large true changes count more.
    """
    true, imagined = array(true, float), array(imagined, float)
    if true.ndim == 0:  # the same action was changed everywhere
        true = np.full(imagined.shape, true)
    if true.shape != imagined.shape or true.ndim == 0:
        raise ValueError(f"true {true.shape} and imagined {imagined.shape} need the same shape")
    group = np.arange(len(true)) if drive is None else np.unique(array(drive), return_inverse=True)[1].reshape(-1)
    if len(group) != len(true):
        raise ValueError(f"drive needs one label for each of the {len(true)} entries of the first axis, got {len(group)}")
    group = np.broadcast_to(group.reshape(-1, *[1] * (true.ndim - 1)), true.shape)
    keep = np.isfinite(true)
    if not np.isfinite(imagined[keep]).all():
        raise ValueError("The imagined change is not finite for some entries with a known true change. Set true to NaN where the quantity could not be read")
    a, b = true[keep], imagined[keep].copy()
    b[np.abs(b) < 1e-9 * np.abs(a).max()] = 0  # rounding errors of a model that ignores the action
    if not (a ** 2).sum() > 0:
        raise ValueError("The true change is zero everywhere, so no effect can be measured")
    group = np.unique(group[keep], return_inverse=True)[1].reshape(-1)
    if group.max() == 0:
        raise ValueError("At least two drives are needed for an interval")
    ceiling = None
    if real is not None:
        real = array(real, float)
        if real.shape != true.shape or not np.isfinite(real[keep]).all():
            raise ValueError("real needs the shape of true, and finite values wherever the true change is known")
        ceiling = float(a @ real[keep] / (a @ a))
        if ceiling > 2:
            warnings.warn(f"The change read from the real later images is {ceiling:.1f} times the true change, but should be about the same. Check the "
                          "units, and that seconds is the time until these images")
    if lowest_ceiling is None:
        lowest_ceiling = LOWEST_CEILING[1 if steps == 1 else 5]
    changed = a != 0
    return Effect(float(a @ b / (a @ a)), resampled(a * b, a * a, group), float((np.sign(b) == np.sign(a))[changed].mean()),
                  ceiling, lowest_ceiling, int(keep.sum()), int(group.max() + 1), points=(a, b))


def true_gap_change(acceleration_change, seconds):
    """Change of the gap to the car ahead (m) when a car accelerates harder by this much (m/s^2) for this long.

    acceleration_change is one number or one per moment, negative for braking. seconds is how long the change is held until the gap is read.

    For recordings, where nobody drove the changed action. It assumes that the car ahead does not react to the car behind it.
    1 m/s^2 for 0.5 s gives 0.125 m. In our simulator it is 0.120 m, since it moves the cars in steps of 0.02 s.
    """
    return -0.5 * array(acceleration_change, float) * array(seconds, float) ** 2
