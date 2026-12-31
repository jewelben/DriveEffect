"""Train a model that predicts latents on our drives, test it, and print it next to the models of the paper. Copy this file and replace MyModel.

    pip install "driveeffect[images] @ git+https://github.com/jewelben/DriveEffect"
    hf auth login                                      # once, after accepting the terms of the dataset
    python latent_model.py --data noise --seeds 1      # a first try: downloads 1.3 GB, and unpacks the images to 1.7 GB
    python latent_model.py --data noise                # noise on the actions of the expert, three seeds: 3.2 GB, and 5 GB
    python latent_model.py --data expert               # normal driving

The first try takes a few minutes, mostly for the download, and prints:

    seed 1, errors of one step on the training drives: {'error': 1.03, 'error_other_actions': 1.09, 'error_no_change': 1.43}
      after 0.5 s: AER 0.91 [0.90, 0.93], ceiling 0.99: correct sign
      after 2.5 s: AER 0.88 [0.88, 0.88], ceiling 1.00: correct sign

It runs as it is, on a CPU, with a very simple MyModel: its latent is the gap to the car ahead that it finds in the image, and a linear regression
imagines the next one. For a model that generates images, start from train_image_model.py.
"""
import argparse

import numpy as np

from driveeffect import check_wrapper, compare_with_paper, evaluate, measure_gap, save, training_images

NONE = 70.0    # m, the latent if no car is ahead


class MyModel:
    """REPLACE: your model. It needs encode and imagine. All inputs are NumPy arrays, the results can also be PyTorch tensors."""

    def __init__(self, drives):
        """Train on drives["images"][i - 2:i + 1] and the actions i - 2, i - 1 and i to predict drives["images"][i + 1], for every i in drives["transitions"]."""
        i = drives["transitions"][:4000]                                      # yours should use all 100,000
        z, a = self.encode(drives["images"][:i[-1] + 2]), drives["action"]
        i = i[self.same_car(z[i - 2], z[i - 1], z[i], z[i + 1])]
        seen = self.seen(z[i - 2], z[i - 1], z[i], a[i - 2], a[i - 1], a[i])
        self.weights = np.linalg.lstsq(seen, z[i + 1] - z[i], rcond=None)[0]

    @staticmethod
    def same_car(*gaps):
        gaps = np.concatenate(gaps, axis=1)
        return (gaps < NONE).all(1) & (np.abs(np.diff(gaps)) < 8).all(1)

    @staticmethod
    def seen(before2, before1, now, action2, action1, action):
        return np.column_stack([np.ones(len(now)), now, now - before1, before1 - before2, action2, action1, action])

    def encode(self, images):
        """[n, 32, 512] gray values from 0 to 255 -> [n, d], one latent vector for each image."""
        return np.nan_to_num(measure_gap(images)[0], nan=NONE)[:, None]

    def imagine(self, images, past_actions, actions):
        """[3, 32, 512] images 0.5 s apart (the last one is now), [2, 2] actions between them, [25, steps, 2] alternatives for the next steps
        -> [25, steps, d], the latent after each step. Actions are acceleration (m/s²) and steering (rad)."""
        n = len(actions)
        z = [np.repeat(k[None], n, 0) for k in self.encode(images)]         # the three latents, and each imagined one after them
        a = [np.repeat(k[None], n, 0) for k in past_actions]
        for step in range(actions.shape[1]):
            a.append(actions[:, step])
            z.append(z[-1] + np.where(self.same_car(*z[-3:])[:, None], self.seen(*z[-3:], *a[-3:]) @ self.weights, 0))
        return np.stack(z[3:], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=("expert", "noise"), default="noise")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="one model for each. 1 GB of images per seed")
    p.add_argument("--states", type=int, default=300, help="fewer for a quick look")
    a = p.parse_args()
    results = []
    for seed in a.seeds:
        model = MyModel(training_images(a.data, seed=seed))
        print(f"seed {seed}, errors of one step on the training drives:", {k: float(f"{v:.3g}") for k, v in check_wrapper(model, a.data, seed=seed).items()})
        results.append(evaluate(model, states=a.states, progress=False))
        for steps, effect in results[-1].items():
            print(f"  after {steps * 0.5:g} s: {effect}")
        save(results[-1], f"my-model-{a.data}-{seed}.json", trained_on=a.data, seed=seed)
    if len(results) > 1:
        print(compare_with_paper(results, name=f"my model, {a.data}", images="three frames + actions"))
    else:
        print("The table with the models of the paper needs at least two seeds, for example --seeds 1 2 3")


if __name__ == "__main__":
    main()
