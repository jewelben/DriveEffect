"""Test a world model that generates images: the gap is measured in the image itself, without latents or a fitted reader."""
from dataclasses import replace

import numpy as np

from .measure import action_effect_ratio, array
from .simulator import load_test

PER_METER, EGO, LANES = 6.0, 102, np.array([4, 12, 20, 28])  # columns per meter, column of the car itself, center row of each lane
ROWS_PER_METER = 2.0
AROUND = (6, 4)  # columns left and right of EGO that belong to every car
DARK = 15.0      # a car is at least this much brighter than the road (the real ones by about 45 and 80 of 255)
JUMP = 8.0       # a gap cannot change by more than this many meters in one step, otherwise it is the gap to another car


def _windows(x, width):
    """Sums of width neighbouring values along the last axis."""
    total = np.cumsum(np.concatenate([np.zeros((*x.shape[:-1], 1)), x], -1), -1)
    return total[..., width:] - total[..., :-width]


def _crossing(profile, at, level, rising):
    """Position between columns at - 1 and at where the profile crosses the level, for each row of profile."""
    n = np.arange(len(profile))
    before, after = profile[n, at - 1], profile[n, at]
    step = after - before if rising else before - after
    part = (level - before if rising else before - level) / np.where(step > 1e-3, step, 1)
    return at - 1 + np.where(step > 1e-3, np.clip(part, 0, 1), 0.5)


def measure_gap(images, batch=2000):
    """(gap, side) in m for images [n, 32, 512] of our simulator in gray values of 0 to 255, real or generated.

    gap is the distance to the car ahead in the same lane, side the position of the car itself across the road. NaN where no car is found.
    On the real later images of the simulator, the change of the gap is read as 0.99 to 1.02 times the true one.
    """
    images = array(images)
    if images.ndim != 3 or images.shape[1:] != (32, 512):
        raise ValueError(f"Expected images of the shape [n, 32, 512], got {images.shape}")
    if not len(images):
        return np.zeros(0), np.zeros(0)
    parts = [_measure(images[i:i + batch].astype(np.float32)) for i in range(0, len(images), batch)]
    return tuple(np.concatenate(p) for p in zip(*parts))


def _measure(x):
    n, rows, columns = np.arange(len(x)), np.arange(32), np.arange(512)
    road = np.median(x.reshape(len(x), -1), 1)
    # The car itself: the brightest four rows around its column, and the center of their brightness.
    own = x[:, :, EGO - AROUND[0]:EGO + AROUND[1]].mean(2) - road[:, None]
    first = _windows(own, 4).argmax(1)
    weight = np.clip(own, 0, None) * (np.abs(rows - (first[:, None] + 1.5)) <= 4)
    center = (weight * rows).sum(1) / np.maximum(weight.sum(1), 1e-9)
    near = np.abs(rows - center[:, None]) <= 1.0
    profile = np.einsum("nrc,nr->nc", x, near / near.sum(1, keepdims=True))
    bright = np.median(profile[:, EGO - AROUND[0]:EGO + AROUND[1]], 1)
    seen = bright - road > DARK
    level = road + (bright - road) / 2
    below = (profile <= level[:, None]) & (columns >= EGO)
    front_at = np.where(below.any(1), below.argmax(1), 500)
    seen &= (front_at > EGO) & (front_at < 500)
    front_at = np.clip(front_at, 1, 499)
    front = _crossing(profile, front_at, level, rising=False)
    # The next car in the lane of the car, not in its own rows: the car may stand beside the center of the lane.
    lane = LANES[np.abs(LANES - center[:, None]).argmin(1)]
    ahead = (x[n, lane - 1] + x[n, lane]) / 2
    smooth = _windows(ahead, 5) / 5
    found = (smooth > (road + 0.3 * (bright - road))[:, None]) & (np.arange(smooth.shape[1]) > front_at[:, None])
    start = found.argmax(1)
    seen &= found.any(1) & (start + 12 < 512)
    start = np.minimum(start, 499)
    top = np.median(ahead[n[:, None], start[:, None] + np.arange(5, 12)], 1)
    middle = road + (top - road) / 2
    up = (ahead >= middle[:, None]) & (columns >= start[:, None])
    rear_at = np.where(up.any(1), up.argmax(1), 511)
    rear = _crossing(ahead, np.maximum(rear_at, 1), middle, rising=True)
    return np.where(seen, (rear - front) / PER_METER, np.nan), np.where(bright - road > DARK, center / ROWS_PER_METER, np.nan)


def followed(gap, now):
    """gap [..., steps] with NaN where no car ahead was found, or where it must be another one. now is the gap in the current image."""
    out, last, since = np.full(gap.shape, np.nan), np.broadcast_to(now, gap.shape[:-1]).copy(), np.zeros(gap.shape[:-1])
    for h in range(gap.shape[-1]):
        since += 1
        with np.errstate(invalid="ignore"):
            ok = np.abs(gap[..., h] - last) <= JUMP * since
        out[..., h] = np.where(ok, gap[..., h], np.nan)
        last, since = np.where(ok, gap[..., h], last), np.where(ok, 0, since)
    return out


def compared(true, read, drive, steps):
    """Effect for true gaps [states, 25] and gaps [states, 25, draws] measured in generated images. The first action is the original one."""
    each = read[:, 1:] - read[:, :1]
    ok, true = np.isfinite(each), true[:, 1:] - true[:, :1]
    enough, pairs = ok.mean(-1) >= 0.5, np.isfinite(true)
    if not (enough & pairs).any():
        raise ValueError("No car ahead was found in the generated images. They need gray values from 0 to 255, as in the training images. A model after very few training steps also gives this error")
    change = np.where(ok, each, 0).sum(-1) / np.maximum(ok.sum(-1), 1)
    effect = action_effect_ratio(np.where(enough, true, np.nan), change, drive=drive, steps=steps)
    return replace(effect, measurable=float((enough & pairs).sum() / pairs.sum()))


def evaluate_images(generate, steps=(1, 5), draws=8, data=None, states=300, progress=True, batch=None, test=None):
    """Action-effect ratio of a model that generates images: {steps: Effect}. No latents and no reader are needed.

    generate(images, past_actions, actions, draw)  [3, 32, 512] uint8, [2, 2], [25, steps, 2], number -> [25, steps, 32, 512]
        inputs as for evaluate. The result are the generated images in gray values from 0 to 255. A model that starts from random noise
        should use the number draw as its seed, and the SAME noise for all 25 actions: the true change after one step is about half a pixel,
        so differences between random images would hide it. The gaps of all draws are averaged.

    Models without random noise can use draws=1.

    batch: give this many test states at once, which is much faster on a GPU. All inputs of generate then have the states as their first
    axis, and the result is [states, 25, steps, 32, 512]. test: other test states than the standard ones, in the form of load_test.
    """
    test = load_test(data) if test is None else test
    known = test["steps"].tolist()
    if not set(steps) <= set(known):
        raise ValueError(f"steps must be among {known}")
    last, at = max(steps), [known.index(s) for s in steps]
    chosen = np.unique(np.linspace(0, len(test["images"]) - 1, states).astype(int))
    now = measure_gap(test["images"][chosen, -1])[0]
    alternatives = test["actions"].shape[1]  # 25 in our test states
    read = np.full((len(chosen), alternatives, draws, last), np.nan)
    for n in range(0, len(chosen), batch or 1):
        i = chosen[n:n + batch] if batch else chosen[n]
        shape = (*np.shape(i), alternatives, last, 32, 512)
        for d in range(draws):
            images = array(generate(test["images"][i], test["past_actions"][i], test["actions"][i][..., :last, :], d))
            if images.shape != shape:
                raise ValueError(f"generate must return {list(shape)}, got {images.shape}")
            read[n:n + (batch or 1), :, d] = measure_gap(images.reshape(-1, 32, 512))[0].reshape(-1, alternatives, last)
        done = min(n + (batch or 1), len(chosen))
        if progress and done // 50 > n // 50:
            print(f"{done} of {len(chosen)} test states", flush=True)
    read = followed(read, now[:, None, None])
    later = test["later_images"][chosen][:, :, at]
    real = measure_gap(later.reshape(-1, 32, 512))[0].reshape(len(chosen), alternatives, 1, len(steps))
    out = {}
    for k, s in enumerate(steps):
        true, drive = test["gap"][chosen][:, :, at[k]], test["drive"][chosen]
        out[s] = replace(compared(true, read[..., s - 1], drive, s), ceiling=compared(true, real[..., k], drive, s).ratio, states=len(chosen))
    return out
