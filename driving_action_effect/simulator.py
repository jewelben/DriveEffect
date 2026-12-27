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

# The same for the two example models that generate images.
REFERENCE_IMAGES = {"image-expert-one-frame": {}, "image-noise-three-frames": {}}

REPOSITORY, REVISION = "jewelben/driving-action-effect", "33c59611b19d19161808a77585c9436fd35dc1aa"  # a fixed version, so that results stay comparable
MEGABYTES = {"test.npz": 274, "images.npy": 1702, "drives.npz": 2}


def data_file(name, data=None):
    """Path of one data file: in the folder `data`, in ACTION_EFFECT_DATA or in ./data. Otherwise it is downloaded once from Hugging Face."""
    folder = data or os.environ.get("ACTION_EFFECT_DATA")
    if not folder and (Path("data") / name).is_file():
        folder = "data"
    if folder:
        path = Path(folder) / name
        if not path.is_file():
            raise FileNotFoundError(f"No {name} in {Path(folder).absolute()}. Without data=... and ACTION_EFFECT_DATA, it is downloaded automatically")
        return path
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.errors import GatedRepoError
    which = {"repo_id": REPOSITORY, "filename": name, "repo_type": "dataset", "revision": REVISION}
    if not isinstance(try_to_load_from_cache(**which), str):
        size = MEGABYTES.get(Path(name).name, 45 if "image-" in name else 72)
        print(f"Downloading {name} ({size} MB) from huggingface.co/datasets/{REPOSITORY}, only once", flush=True)
    try:
        return Path(hf_hub_download(**which))
    except GatedRepoError as e:
        raise PermissionError(f"The data need a free Hugging Face account. Accept the terms once on https://huggingface.co/datasets/{REPOSITORY}, "
                              "then log in on this computer with: hf auth login") from e


def load_test(data=None):
    """The 300 test states as a dictionary of arrays (see README)."""
    with np.load(data_file("test.npz", data), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def training_images(name, data=None):
    """Training drives, name "expert" or "noise", as a dictionary of arrays (see README). The images stay on disk until they are used."""
    if name not in ("expert", "noise"):
        raise ValueError(f'name must be "expert" or "noise", got {name!r}')
    with np.load(data_file(f"train/{name}/drives.npz", data), allow_pickle=False) as f:
        return {"images": np.load(data_file(f"train/{name}/images.npy", data), mmap_mode="r"), **{k: f[k] for k in f.files}}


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
        latent after each step, in the space of encode. For a model that generates images, use evaluate_images.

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

