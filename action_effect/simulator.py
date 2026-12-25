"""Test a world model that was trained on the images of our highway simulator."""
import os
from pathlib import Path

import numpy as np

from .measure import action_effect_ratio
from .reader import fit_reader

# Action-effect ratio after one and five steps. The examples are the four models that come with the tool; the paper gives means over 8 (one
# frame) or 5 (three frames) models that were trained with different seeds.
REFERENCE = {
    "expert-one-frame": {1: -13.98, 5: -2.22}, "noise-one-frame": {1: -0.23, 5: -0.03},
    "expert-three-frames": {1: -15.38, 5: -2.82}, "noise-three-frames": {1: 0.57, 5: 0.58},
}


def data_folder(data=None):
    folder = Path(data or os.environ.get("ACTION_EFFECT_DATA", "data"))
    if not folder.is_dir():
        raise FileNotFoundError(f"No data in {folder.absolute()}. Download them (see README) and give the folder as data=... or in ACTION_EFFECT_DATA")
    return folder


def load_test(data=None):
    """The 300 test states as a dictionary of arrays (see README)."""
    with np.load(data_folder(data) / "test.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def training_images(name, data=None):
    """Training drives, name "expert" or "noise", as a dictionary of arrays (see README). The images stay on disk until they are used."""
    folder = data_folder(data) / "train" / name
    with np.load(folder / "drives.npz", allow_pickle=False) as f:
        return {"images": np.load(folder / "images.npy", mmap_mode="r"), **{k: f[k] for k in f.files}}


def latents_of(model, images, batch):
    out = [np.asarray(model.encode(images[i:i + batch]), dtype=np.float64) for i in range(0, len(images), batch)]
    if out[0].ndim != 2 or len(out[0]) != min(batch, len(images)):
        raise ValueError(f"encode must return one latent vector per image, got {out[0].shape} for {min(batch, len(images))} images")
    return np.concatenate(out)


def check_wrapper(model, trained_on="noise", data=None, moments=300, seed=0):
    """Whether encode and imagine receive the inputs that the model was trained with: errors of one imagined step on training drives.

    Returns {"error", "error_other_actions", "error_no_change"}: the mean squared error of the imagined latent, the same with the actions of other
    moments, and the error of keeping the current latent. "error" should be about as large as the prediction loss of this model at
    the end of its training, and below "error_no_change". If it is larger, check the order, unit and timing of the actions and the
    scaling of the images. If other actions make no difference, the model hardly uses them, or never receives them.
    """
    d = training_images(trained_on, data)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(d["transitions"], moments, replace=False))
    truth, now = (latents_of(model, np.asarray(d["images"][rows + k]), 250) for k in (1, 0))
    errors = []
    for i, z in zip(rows, truth):  # the recorded action and 24 of other moments, as many alternatives as in the test
        actions = d["action"][np.r_[i, rng.choice(d["transitions"], 24)]][:, None].astype(float)
        imagined = np.asarray(model.imagine(np.array(d["images"][i - 2:i + 1]), d["action"][i - 2:i].astype(float), actions))
        errors.append(((imagined[:, 0] - z) ** 2).mean(1))
    errors = np.stack(errors)
    return {"error": float(errors[:, 0].mean()), "error_other_actions": float(errors[:, 1:].mean()), "error_no_change": float(np.mean((now - truth) ** 2))}


def evaluate(model, steps=(1, 5), data=None, states=300, batch=250, progress=True):
    """Action-effect ratio for the gap to the car ahead: {steps: Effect}.

    model needs two functions that take and return NumPy arrays:

    encode(images)                          [n, 32, 512] uint8 -> [n, d]
        one latent vector per image
    imagine(images, past_actions, actions)  [3, 32, 512] uint8, [2, 2], [25, steps, 2] -> [25, steps, d]
        images are 0.5 s apart, oldest first, and images[-1] is now. past_actions were taken between them. actions are 25
        alternatives for the next steps: [..., 0] acceleration (m/s^2) and [..., 1] steering (rad), each held for 0.5 s. The result is the imagined
        latent after each step, in the space of encode. A model that generates images returns encode of its images.

    steps can be 1, 5 and 10. states below 300 gives a quick look with wider intervals. Run check_wrapper first: a wrong order or unit
    of the actions still gives plausible effects.
    """
    test = load_test(data)
    known = test["steps"].tolist()
    if not set(steps) <= set(known):
        raise ValueError(f"steps must be among {known}")
    last, at = max(steps), [known.index(s) for s in steps]
    read, r2 = fit_reader(latents_of(model, test["reader_images"], batch), test["reader_gap"], test["reader_drive"])
    # equally spread over the drives, which are in order
    chosen = np.unique(np.linspace(0, len(test["images"]) - 1, states).astype(int))
    imagined, real = [], []
    for n, i in enumerate(chosen):
        z = np.asarray(model.imagine(test["images"][i], test["past_actions"][i], test["actions"][i, :, :last]), dtype=np.float64)
        if z.ndim != 3 or z.shape[:2] != (25, last):
            raise ValueError(f"imagine must return [25, {last}, d], got {z.shape}")
        imagined.append(read(z[:, np.array(steps) - 1].reshape(-1, z.shape[-1])).reshape(25, len(steps)))
        later = test["later_images"][i][:, at]
        real.append(read(latents_of(model, later.reshape(-1, *later.shape[2:]), batch)).reshape(25, len(steps)))
        if progress and (n + 1) % 50 == 0:
            print(f"{n + 1} of {len(chosen)} test states", flush=True)

    def change(x):  # the first alternative is the original action
        return x[:, 1:] - x[:, :1]
    true = test["gap"][chosen][:, :, at]
    out = {s: action_effect_ratio(change(true)[..., k], change(np.stack(imagined))[..., k], change(np.stack(real))[..., k], test["drive"][chosen], steps=s)
           for k, s in enumerate(steps)}
    if progress:
        print(f"The gap is read from single images with an R^2 of {r2:.2f}.")
    return out

