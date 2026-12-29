"""Test a world model that was trained on the images of our highway simulator."""
import os
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from .measure import action_effect_ratio, array
from .reader import fit_reader

# Action-effect ratio after one and five steps. The examples are the four models that come with the tool; the paper gives means over 8 (one
# frame) or 5 (three frames) models that were trained with different seeds.
REFERENCE = {
    "expert-one-frame": {1: -13.98, 5: -2.22}, "noise-one-frame": {1: -0.23, 5: -0.03},
    "expert-three-frames": {1: -15.38, 5: -2.82}, "noise-three-frames": {1: 0.57, 5: 0.58},
}

# The same for the two example models that generate images.
REFERENCE_IMAGES = {"image-expert-one-frame": {1: -18.27, 5: -3.17}, "image-noise-three-frames": {1: 1.06, 5: 1.01}}

REPOSITORY, REVISION = "jewelben/DriveEffect", "68b20f2189c88aae03ccdf394b1d72e3b004ba7b"  # a fixed version, so that results stay comparable
DATA_VERSION = "v1.1"  # its name on Hugging Face
MEGABYTES = {"test.npz": 274, "-00000-of-00003.parquet": 379, "-00001-of-00003.parquet": 379, "-00002-of-00003.parquet": 226, "-00000-of-00001.parquet": 76}


def data_file(name, data=None):
    """Path of one data file: in the folder `data`, in DRIVEEFFECT_DATA or in ./data. Otherwise it is downloaded once from Hugging Face."""
    folder = data or os.environ.get("DRIVEEFFECT_DATA")
    if not folder and (Path("data") / name).is_file():
        folder = "data"
    if folder:
        path = Path(folder) / name
        if not path.is_file():
            raise FileNotFoundError(f"No {name} in {Path(folder).absolute()}. Without data=... and DRIVEEFFECT_DATA, it is downloaded automatically")
        return path
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.errors import RepositoryNotFoundError  # also raised without a login, and before the terms are accepted
    which = {"repo_id": REPOSITORY, "filename": name, "repo_type": "dataset", "revision": REVISION}
    if not isinstance(try_to_load_from_cache(**which), str):
        size = next((mb for end, mb in MEGABYTES.items() if name.endswith(end)), 45 if "image-" in name else 274 if "test-" in name else 72)
        print(f"Downloading {name} ({size} MB) from huggingface.co/datasets/{REPOSITORY}, only once", flush=True)
    try:
        return Path(hf_hub_download(**which))
    except RepositoryNotFoundError as e:
        raise PermissionError(f"The data need a free Hugging Face account. Accept the terms once on https://huggingface.co/datasets/{REPOSITORY}, "
                              "then log in on this computer with: hf auth login") from e


def load_test(data=None, seed=1):
    """The 300 test states as a dictionary of arrays (see docs/guide.md).

    seed 1 is the standard test for every model. The paper tests its models of the seeds 2 to 8 on states of their own, only needed to repeat its results.
    """
    with np.load(data_file("test.npz" if seed == 1 else f"table1/test-{seed}.npz", data), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def pixels(cells):
    import io
    from PIL import Image
    return np.stack([np.asarray(Image.open(io.BytesIO(c))) for c in cells])


def unpack(files, folder):
    """Write the images and columns of some Parquet files as NumPy files, which are faster to read in random order. Done once."""
    import pyarrow.parquet as pq
    folder.mkdir(parents=True, exist_ok=True)
    parts = [pq.ParquetFile(f) for f in files]
    n, at = sum(p.metadata.num_rows for p in parts), 0
    print(f"Unpacking {n} images to {folder}, only once", flush=True)
    mine = f".{os.getpid()}.tmp"  # so that two programs that start together do not disturb each other
    images, columns = np.lib.format.open_memmap(folder / ("images" + mine), "w+", np.uint8, (n, 32, 512)), []
    for part in parts:
        for rows in part.iter_batches(1000):
            images[at:at + len(rows)] = pixels(rows.column("image").field("bytes").to_pylist())
            columns.append(rows.drop_columns(["image"]))
            at += len(rows)
    images.flush()
    del images  # Windows cannot rename a file that is still open

    def column(name, kind, empty=None):
        x = [c.column(name) for c in columns]
        return np.concatenate([(v if empty is None else v.fill_null(empty)).to_numpy(zero_copy_only=False) for v in x]).astype(kind)
    with open(folder / ("drives" + mine), "wb") as f:
        np.savez(f, drive=column("drive", np.int64), transitions=np.flatnonzero(column("transition", bool)), gap=column("gap", np.float32, np.nan),
                 action=np.stack([column("acceleration", np.float32, np.nan), column("steering", np.float32, np.nan)], 1),
                 car_ahead=column("car_ahead", np.int32, -1), speed=column("speed", np.float32))
    os.replace(folder / ("drives" + mine), folder / "drives.npz")
    os.replace(folder / ("images" + mine), folder / "images.npy")  # last: this file shows that the folder is complete


def training_images(name, seed=1, split="train", data=None):
    """Drives of the simulator, name "expert" or "noise", as a dictionary of arrays (see docs/guide.md). The images stay on disk until they are used.

    seed   1, 2 or 3: the drives that our models of this seed were trained on
    split  "train", or "validation": 100 drives of seed 1 that none of our models was trained on
    """
    if name not in ("expert", "noise"):
        raise ValueError(f'name must be "expert" or "noise", got {name!r}')
    if split not in ("train", "validation") or seed not in (1, 2, 3) or (split == "validation" and seed != 1):
        raise ValueError(f'split must be "train" with seed 1, 2 or 3, or "validation" with seed 1, got split={split!r}, seed={seed!r}')
    part = f"train_seed{seed}" if seed > 1 else split
    count = 1 if split == "validation" else 3
    try:
        import PIL.Image  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except ImportError as e:
        raise ImportError('The training images need two more packages: pip install "driveeffect[images] @ git+https://github.com/jewelben/DriveEffect"') from e
    files = [data_file(f"{name}/{part}-{i:05d}-of-{count:05d}.parquet", data) for i in range(count)]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "driveeffect" / REVISION[:8] / f"{name}-{part}"
    if not (cache / "images.npy").is_file():
        unpack(files, cache)
    with np.load(cache / "drives.npz", allow_pickle=False) as f:
        return {"images": np.load(cache / "images.npy", mmap_mode="r"), **{k: f[k] for k in f.files}}


def latents_of(model, images, batch):
    out = [array(model.encode(images[i:i + batch]), np.float64) for i in range(0, len(images), batch)]
    if out[0].ndim != 2 or len(out[0]) != min(batch, len(images)):
        raise ValueError(f"encode must return one latent vector per image, got {out[0].shape} for {min(batch, len(images))} images")
    return np.concatenate(out)


def check_wrapper(model, trained_on, data=None, moments=300, seed=1):
    """Whether encode and imagine receive the inputs that the model was trained with: errors of one imagined step on training drives.

    trained_on: "expert" or "noise", the drives that the model was trained on, and seed: 1, 2 or 3, as for training_images.

    Returns {"error", "error_other_actions", "error_no_change"}: the mean squared error of the imagined latent, the same with the actions of other
    moments, and the error of keeping the current latent. "error" should be about as large as the prediction loss of this model at
    the end of its training, and below "error_no_change". If it is larger, check the order, unit and timing of the actions and the
    scaling of the images. "error_other_actions" should be larger than "error". If both are nearly equal, the current
    action does not reach the model, or the model has not learned to use it yet. If it is smaller, the actions probably arrive in a wrong form.
    A warning is only printed for a larger error than "error_no_change", exactly equal errors, and a smaller "error_other_actions".
    """
    d = training_images(trained_on, seed=seed, data=data)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(d["transitions"], moments, replace=False))
    truth, now = (latents_of(model, np.asarray(d["images"][rows + k]), 250) for k in (1, 0))
    errors = []
    for i, z in zip(rows, truth):  # the recorded action and 24 of other moments, as many alternatives as in the test
        actions = d["action"][np.r_[i, rng.choice(d["transitions"], 24)]][:, None].astype(float)
        imagined = array(model.imagine(np.array(d["images"][i - 2:i + 1]), d["action"][i - 2:i].astype(float), actions))
        errors.append(((imagined[:, 0] - z) ** 2).mean(1))
    errors = np.stack(errors)
    error, other, still = float(errors[:, 0].mean()), float(errors[:, 1:].mean()), float(np.mean((now - truth) ** 2))
    if error >= still:
        warnings.warn("The error is not below that of keeping the current latent. Check the order and scaling of the images, and the order and unit of the actions")
    if abs(other - error) <= 1e-6 * error:
        warnings.warn("The actions of other moments give the same error, so the model does not use the current action, or never receives it")
    elif other < error:
        warnings.warn("The actions of other moments give a smaller error than the recorded one. Check the order, unit and timing of the actions")
    return {"error": error, "error_other_actions": other, "error_no_change": still}


def evaluate(model, steps=(1, 5), data=None, states=300, batch=250, progress=True, test=None):
    """Action-effect ratio for the gap to the car ahead: {steps: Effect}.

    model needs two functions that take NumPy arrays and return NumPy arrays or PyTorch tensors:

    encode(images)                          [n, 32, 512] uint8 -> [n, d]
        one latent vector per image
    imagine(images, past_actions, actions)  [3, 32, 512] uint8, [2, 2], [25, steps, 2] -> [25, steps, d]
        images are 0.5 s apart, oldest first, and images[-1] is now. past_actions were taken between them. actions are 25
        alternatives for the next steps: [..., 0] acceleration (m/s^2) and [..., 1] steering (rad), each held for 0.5 s. The result is the imagined
        latent after each step, in the space of encode. For a model that generates images, use evaluate_images.

    steps can be 1, 5 and 10. states below 300 gives a quick look with wider intervals. Run check_wrapper first: a wrong order or unit
    of the actions still gives plausible effects. test: other test states than the standard ones, in the form of load_test.
    """
    test = load_test(data) if test is None else test
    known = test["steps"].tolist()
    if not set(steps) <= set(known):
        raise ValueError(f"steps must be among {known}")
    last, at = max(steps), [known.index(s) for s in steps]
    read, r2 = fit_reader(latents_of(model, test["reader_images"], batch), test["reader_gap"], test["reader_drive"])
    # equally spread over the drives, which are in order
    chosen = np.unique(np.linspace(0, len(test["images"]) - 1, states).astype(int))
    imagined, real, alternatives = [], [], test["actions"].shape[1]  # 25 in our test states
    for n, i in enumerate(chosen):
        z = array(model.imagine(test["images"][i], test["past_actions"][i], test["actions"][i, :, :last]), np.float64)
        if z.ndim != 3 or z.shape[:2] != (alternatives, last):
            raise ValueError(f"imagine must return [{alternatives}, {last}, d], got {z.shape}")
        imagined.append(read(z[:, np.array(steps) - 1].reshape(-1, z.shape[-1])).reshape(alternatives, len(steps)))
        later = test["later_images"][i][:, at]
        real.append(read(latents_of(model, later.reshape(-1, *later.shape[2:]), batch)).reshape(alternatives, len(steps)))
        if progress and (n + 1) % 50 == 0:
            print(f"{n + 1} of {len(chosen)} test states", flush=True)

    def change(x):  # the first alternative is the original action
        return x[:, 1:] - x[:, :1]
    true = test["gap"][chosen][:, :, at]
    out = {s: replace(action_effect_ratio(change(true)[..., k], change(np.stack(imagined))[..., k], change(np.stack(real))[..., k], test["drive"][chosen], steps=s),
                      states=len(chosen)) for k, s in enumerate(steps)}
    if progress:
        print(f"The gap is read from single images with an R^2 of {r2:.2f}.")
    return out

