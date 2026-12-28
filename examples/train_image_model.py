"""Train a small world model that generates images, and measure whether it learned the correct effect of an action.

    pip install "driving-action-effect[examples,images] @ git+https://github.com/jewelben/driving-action-effect"
    hf auth login                                                       # once, after accepting the terms of the dataset
    python train_image_model.py --data noise --images 3                 # noise on the driver's actions, visible motion
    python train_image_model.py --data expert --images 1                # normal driving, single frame

Training needs a GPU with about 10 GB and took 25 minutes on an RTX PRO 5000. This is the image model of the paper: it sees the last image (or the last three with the two actions
between them) and the action, and generates the next image with flow matching (Lipman et al. 2022).

To try your own model, replace ImageModel and loss_of. The rest of this file uses from the model:

    model.images                                        how many images it sees, 1 or 3
    model.next_image(before, actions, noise)            [n, images, 32, 512] gray values, [n, 3, 2], [n, 1, 32, 512] -> [n, 32, 512], for the check on
                                                        the validation drives. actions: the two past ones, then the current one
    model.generate(images, past_actions, actions, draw) [states, 3, 32, 512], [states, 2, 2], [states, 25, steps, 2], number
                                                        -> [states, 25, steps, 32, 512], for evaluate_images. Without the states axis, leave out batch=

For a model that predicts latents, keep Drives and use check_wrapper and evaluate at the end, see docs/guide.md.
"""
import argparse
import time

import numpy as np
import torch

from driving_action_effect import evaluate_images, measure_gap, training_images
from driving_action_effect.image_model import ImageModel, scaled

BATCH, RATE, AVERAGE = 128, 3e-4, 0.999
SENSOR = 0.12  # standard deviation of the sensor noise in the images, in the scale of the network


class Drives:
    """Batches of three images, the three actions that follow them, and the next image. Images stay on the device as uint8 (2 GB)."""

    def __init__(self, name, seed, split, device):
        d = training_images(name, seed=seed, split=split)
        self.images = torch.from_numpy(np.array(d["images"])).to(device)
        self.actions = torch.from_numpy(d["action"]).to(device)
        self.rows = torch.from_numpy(d["transitions"]).to(device)

    def batch(self, i):
        now = self.rows[i]
        past = now[:, None] + torch.arange(-2, 1, device=now.device)
        return self.images[past], self.actions[past], self.images[now + 1]


def loss_of(model, before, actions, following):
    """Flow matching: remove noise of a random strength from the next image."""
    clean = scaled(following)[:, None]
    t = torch.rand(len(clean), device=clean.device).clamp(1e-4, 1 - 1e-3)
    share = t[:, None, None, None]
    noisy = (1 - share) * torch.randn_like(clean) + share * clean
    weight = 1 / SENSOR ** 2 + (share / (1 - share)) ** 2  # errors count relative to what the sensor noise alone would leave
    return (weight * (model.clean(noisy, t, scaled(before[:, 3 - model.images:]), model.scaled_actions(actions)) - clean) ** 2).mean()


@torch.inference_mode()
def check(model, drives, moments=1000):
    """Validation, without any changed action: how well does the generated change of the gap follow the real one, for the action that was driven?"""
    i = torch.linspace(0, len(drives.rows) - 1, moments).long().to(drives.rows.device)
    before, actions, following = drives.batch(i)
    noise = torch.randn((moments, 1, 32, 512), generator=torch.Generator().manual_seed(0)).to(before.device)
    new = torch.cat([model.next_image(before[k:k + 200, 3 - model.images:], actions[k:k + 200], noise[k:k + 200]) for k in range(0, moments, 200)])
    now, real, made = (measure_gap(x.round().to(torch.uint8).cpu().numpy())[0] for x in (before[:, -1].float(), following.float(), new))
    same = np.abs(real - now) < 4  # otherwise another car is ahead
    ok = same & (np.abs(made - now) < 8)
    error, change = (made - real)[ok], (real - now)[ok]
    return f"gap found in {ok.sum() / same.sum():.0%} of the generated images, R2 of the change {1 - (error ** 2).mean() / change.var():.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=("expert", "noise"), default="noise")
    p.add_argument("--images", type=int, choices=(1, 3), default=3, help="images that the model sees. With 3, it also receives the two actions between them")
    p.add_argument("--seed", type=int, choices=(1, 2, 3), default=1, help="training drives and random numbers")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--states", type=int, default=300, help="test states")
    p.add_argument("--draws", type=int, default=2, help="generated images per action whose gaps are averaged. The paper uses 8, which takes four times as long")
    p.add_argument("--out", help="file for the trained weights (.pt)")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("No GPU found, so this will be very slow", flush=True)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    train, validation = Drives(a.data, a.seed, "train", device), Drives(a.data, 1, "validation", device)
    model, mean = (ImageModel(a.images, a.images).to(device, memory_format=torch.channels_last) for _ in range(2))
    mean.load_state_dict(model.state_dict())  # the average of the weights over the last steps is what we use in the end
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=1e-3)
    order, total, began = torch.empty(0, dtype=torch.long), 0.0, time.time()
    for step in range(1, a.steps + 1):
        if len(order) < BATCH:
            order = torch.randperm(len(train.rows))
        i, order = order[:BATCH].to(device), order[BATCH:]
        for g in optimizer.param_groups:
            g["lr"] = RATE * min(1, step / 500)
        loss = loss_of(model, *train.batch(i))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(mean.parameters()), list(model.parameters()), 1 - min(AVERAGE, (1 + step) / (10 + step)))
        total += loss.detach()
        if step % 500 == 0 or step == a.steps:
            print(f"step {step}: loss {float(total) / (step % 500 or 500):.3f}, {(time.time() - began) / 60:.1f} min", flush=True)
            total = 0.0
        if step % 5000 == 0 or step == a.steps:
            print("   validation:", check(mean, validation), flush=True)
    if a.out:
        torch.save({"model": mean.state_dict(), "images": a.images, "actions": a.images}, a.out)
    print(f"Trained on {a.data} with {a.images} image(s), seed {a.seed}. Effect of the acceleration on the gap, divided by the true effect:")
    for steps, effect in evaluate_images(mean.generate, batch=20, states=a.states, draws=a.draws).items():
        print(f"after {steps * 0.5:g} s: {effect}", flush=True)


if __name__ == "__main__":
    main()
