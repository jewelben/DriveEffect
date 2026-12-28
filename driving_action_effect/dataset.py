"""Check a driving dataset: would a model that sees a single frame learn a reversed effect from it?"""
import warnings
from dataclasses import dataclass, replace

import numpy as np

from .measure import RESAMPLES, sign


@dataclass(frozen=True)
class DatasetCheck:
    """Effect of the acceleration on the gap that regression finds, over the true effect: 1 is correct, below 0 reversed."""
    one_image: tuple     # (value, low, high)
    three_images: tuple
    samples: int
    drives: int
    seconds: float
    left_out: str = ""

    def __str__(self):
        def line(name, r):
            return f"{name:13s} {r[0]:7.2f} [{r[1]:.2f}, {r[2]:.2f}]  {sign(r[0], r[1:])}"
        return "\n".join((line("single frame", self.one_image), line("three frames", self.three_images),
                          f"{self.samples} moments of {self.drives} drives, steps of {self.seconds} s{self.left_out}"))


def slope(seen, action, change, group, draws):
    """Slope of change on action with quadratic terms of what is seen as controls, and its 95% interval over drives."""
    z = (seen - seen.mean(0)) / seen.std(0)
    z = np.column_stack([z, z ** 2] + [z[:, p] * z[:, q] for p in range(z.shape[1]) for q in range(p)])
    z = np.column_stack([action, np.ones(len(action)), (z - z.mean(0)) / z.std(0)])
    order = np.argsort(group, kind="stable")
    parts = np.split(order, np.searchsorted(group[order], np.arange(1, group.max() + 1)))
    gram, moment = np.stack([z[i].T @ z[i] for i in parts]), np.stack([z[i].T @ change[i] for i in parts])

    def fit(weight):
        return np.linalg.lstsq(np.tensordot(weight, gram, 1), weight @ moment, rcond=None)[0][0]
    return (fit(np.ones(len(parts))), *np.percentile([fit(d) for d in draws], [2.5, 97.5]))


def check_dataset(gaps, acceleration, drive, seconds=0.5, seed=0):
    """Regression of the next change of the gap on the acceleration, given what a single frame or three frames show.

    gaps          [n, 4]: gap to the same car ahead (m) two steps ago, one step ago, now, and one step later
    acceleration  [n]: mean acceleration of the ego car from now to the next step (m/s^2)
    drive         [n]: which drive the moment comes from. The interval draws whole drives
    """
    gaps, acceleration = np.asarray(gaps, float), np.asarray(acceleration, float)
    if gaps.ndim != 2 or gaps.shape[1] != 4 or len(gaps) != len(acceleration) or not (np.isfinite(gaps).all() and np.isfinite(acceleration).all()):
        raise ValueError("gaps must be [n, 4] and acceleration [n], without missing values")
    group = np.unique(np.asarray(drive), return_inverse=True)[1].reshape(-1)
    k = group.max() + 1
    if k < 2 or len(group) != len(gaps):
        raise ValueError("drive needs one label per moment, with at least two drives")
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=RESAMPLES).astype(float)
    now, change, truth = gaps[:, 2], gaps[:, 3] - gaps[:, 2], -0.5 * seconds ** 2

    def over_truth(seen):
        value, low, high = slope(seen, acceleration, change, group, draws)
        return float(value / truth), float(high / truth), float(low / truth)
    moved = np.column_stack([gaps[:, 2] - gaps[:, 1], gaps[:, 1] - gaps[:, 0]])
    return DatasetCheck(over_truth(now[:, None]), over_truth(np.column_stack([now, moved])), len(gaps), int(k), seconds)


def check_table(gap, speed, drive, car_ahead=None, seconds=0.5, slowest=3.0, farthest=60.0, strongest=5.0, seed=0):
    """check_dataset for a table with one row per step, ordered by time within each drive.

    gap        gap to the car ahead (m), NaN without one (not 0)
    speed      ego speed (m/s). The acceleration is its change until the next row
    car_ahead  an identifier of the car ahead. A moment only counts while it stays the same, since the gap jumps otherwise.
               Give it whenever it is known
    seconds    time between two rows. About 0.5 s is a good choice: resample faster recordings first
    Moments below the slowest speed (m/s), beyond the farthest gap (m) or with a stronger acceleration (m/s^2) are left out.
    """
    gap, speed = np.asarray(gap, float), np.asarray(speed, float)
    _, first, drive = np.unique(np.asarray(drive), return_index=True, return_inverse=True)
    drive = np.argsort(np.argsort(first))[drive.reshape(-1)]  # numbered as they appear, whether they are named by numbers or text
    if (gap <= 0).any():
        raise ValueError(f"{int((gap <= 0).sum())} gaps are not positive. Rows without a car ahead need NaN")
    if np.nanmax(speed) > 70:
        warnings.warn(f"The highest speed is {np.nanmax(speed):.0f} m/s. Is it given in km/h?")
    if car_ahead is None:
        warnings.warn("Without car_ahead, a change of the car ahead counts as a change of the gap, which can distort both values")
    ahead = np.zeros(len(gap), int) if car_ahead is None else np.unique(np.asarray(car_ahead), return_inverse=True)[1].reshape(-1)
    if not len(gap) == len(speed) == len(drive) == len(ahead):
        raise ValueError("All columns need the same length")
    i = np.arange(2, len(gap) - 1)
    window = i[:, None] + np.arange(-2, 2)
    acceleration = (speed[i + 1] - speed[i]) / seconds
    good = np.isfinite(gap[window]).all(1) & (drive[window] == drive[i, None]).all(1) & (ahead[window] == ahead[i, None]).all(1)
    good &= (np.nan_to_num(speed[i], nan=-1) >= slowest) & (np.nan_to_num(gap[i], nan=np.inf) <= farthest) & (np.abs(np.nan_to_num(acceleration, nan=np.inf)) < strongest)
    if not good.any():
        raise ValueError("No moment has four consecutive rows with the same car ahead, within the limits for speed, gap and acceleration. "
                         "Are the rows sorted by time within each drive?")
    left_out = (f"\n{len(gap) - good.sum()} of {len(gap)} rows are left out: fewer than four rows with the same car ahead, "
                f"below {slowest:g} m/s, beyond {farthest:g} m or above {strongest:g} m/s^2")
    return replace(check_dataset(gap[window[good]], acceleration[good], drive[i[good]], seconds, seed), left_out=left_out)
