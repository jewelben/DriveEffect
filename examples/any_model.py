"""Measure the action-effect ratio of any driving world model, trained on any data. Copy this file and replace the three parts marked REPLACE.

    pip install git+https://github.com/jewelben/DriveEffect
    python any_model.py

It runs in a second, without data or a GPU, since the models and the images below are made up: an image is one row of pixels along the lane, and a
model imagines the image 0.5 s later. One model has the correct effect, the other one the reversed effect. The steps are the same for your model:

    1. choose moments of drives that were not used for training
    2. imagine the future twice, with the recorded action and with a changed one
    3. read the gap to the car ahead (m) from both imagined futures, for example with a car detector and the camera, or a depth model
    4. compare the imagined change of the gap with the true one
"""
import numpy as np

from driveeffect import action_effect_ratio, true_gap_change

SECONDS = 0.5     # from the change of the action to the image from which the gap is read
PER_METER = 6     # pixels


def draw(gap, noise):
    """An image: the road is dark (0), and the car ahead is bright (1) and 5 m long. The front of our car is at the first pixel."""
    pixel = np.arange(600)
    return np.clip(pixel + 1 - gap * PER_METER, 0, 1) - np.clip(pixel + 1 - (gap + 5) * PER_METER, 0, 1) + noise


def read_gap(image):
    """REPLACE: the gap to the car ahead in m, read from one image. NaN if there is none."""
    seen = image > 0.5
    if not seen.any():
        return np.nan
    first = seen.argmax()                          # the first bright pixel, and the brightness of the one before for a part of a pixel
    return (first + 1 - np.clip(image[first - 1:first + 1], 0, 1).sum()) / PER_METER


class MyModel:
    """REPLACE: your world model. This one knows how fast the gap closes, and has the effect of the acceleration that we give it."""

    def __init__(self, effect):
        self.effect = effect

    def imagine(self, moment, acceleration):
        """The image after SECONDS."""
        gap = moment["gap"] - moment["closing"] * SECONDS + self.effect * true_gap_change(acceleration, SECONDS)
        return draw(gap, moment["noise"])          # a model with random noise has to use the same noise for both actions


def real_image(moment, acceleration):
    """The image that really follows, which only a simulator can give for both actions. With recordings, delete this function and the lines with "real" in measure."""
    return draw(moment["gap"] - moment["closing"] * SECONDS + true_gap_change(acceleration, SECONDS), moment["noise"])


def moments(drives=40, each=10):
    """REPLACE: moments of recorded drives, with what your model needs to imagine the future."""
    rng = np.random.default_rng(0)
    return [dict(drive=d, gap=rng.uniform(15, 50), closing=rng.uniform(-3, 5), acceleration=rng.normal(0, 0.5), noise=rng.normal(0, 0.02, 600))
            for d in range(drives) for _ in range(each)]


def measure(model, chosen, change=-1.0):
    """change: how much harder the car accelerates in the second future (m/s², negative: it brakes harder)."""
    gaps = []
    real = []
    for m in chosen:
        actions = (m["acceleration"], m["acceleration"] + change)
        gaps.append([read_gap(model.imagine(m, a)) for a in actions])
        real.append([read_gap(real_image(m, a)) for a in actions])
    gaps = np.array(gaps)
    real = np.array(real)
    true = np.full(len(gaps), true_gap_change(change, SECONDS))    # +0.125 m: braking harder opens the gap
    true[~np.isfinite(gaps).all(1)] = np.nan                       # moments in which no gap was found are left out
    return action_effect_ratio(
        true=true, imagined=gaps[:, 1] - gaps[:, 0],
        real=real[:, 1] - real[:, 0],                              # how well read_gap finds the change in real images, 1 is perfect
        drive=[m["drive"] for m in chosen], steps=1)


if __name__ == "__main__":
    print("A model with the correct effect: ", measure(MyModel(effect=1), moments()))
    print("A model with a reversed effect:  ", measure(MyModel(effect=-1), moments()))
