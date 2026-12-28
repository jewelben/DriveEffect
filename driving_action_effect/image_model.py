"""The image model of the paper: it generates the next image from a single frame or three frames and the action, with flow matching.

There is no encoder and no latent. Its results are measured in the generated images, see images.py. How to train it: examples/train_image_model.py
"""
import math
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRAY, RANGE = 170.0, 32.0  # gray value of the road, and the scale of the images for the network
SPREAD = 0.45              # standard deviation of the images in this scale
ACTION = (1.0, 0.02)       # scale of the actions, m/s^2 and rad
CELL = (2, 4)              # the network works on cells of 2 x 4 pixels, nothing is lost


class Block(nn.Module):
    def __init__(self, a, b, inner):
        super().__init__()
        self.first, self.conv1 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.second, self.conv2 = nn.GroupNorm(8, b, affine=False), nn.Conv2d(b, b, 3, padding=1)
        self.condition, self.short = nn.Linear(inner, 2 * b), nn.Conv2d(a, b, 1) if a != b else nn.Identity()
        nn.init.zeros_(self.conv2.weight), nn.init.zeros_(self.conv2.bias)

    def forward(self, x, e):
        scale, shift = self.condition(e)[:, :, None, None].chunk(2, 1)
        h = self.conv1(F.silu(self.first(x)))
        return self.short(x) + self.conv2(F.silu(self.second(h) * (1 + scale) + shift))


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm, self.three, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.three(self.norm(x)).reshape(n, 3, 4, c // 4, h * w).transpose(-1, -2).unbind(1)
        return x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(n, c, h, w))


class ImageModel(nn.Module):
    """images: how many images the model sees, 1 or 3. actions: 1 for the current action only, 3 also for the two before it."""

    def __init__(self, images=1, actions=1, widths=(64, 128, 256), blocks=2):
        super().__init__()
        self.images, self.actions, self.widths = images, actions, widths
        inner, pixels, (h, w) = 4 * widths[0], CELL[0] * CELL[1], (32 // CELL[0], 512 // CELL[1])
        self.start = nn.Conv2d((images + 1) * pixels, widths[0], 3, padding=1)
        self.place = nn.ParameterList([nn.Parameter(torch.randn(1, c, h >> i, w >> i) * 0.02) for i, c in enumerate(widths)])
        self.time = nn.Sequential(nn.Linear(64, inner), nn.SiLU(), nn.Linear(inner, inner))
        self.act = nn.Sequential(nn.Linear(2 * actions, inner), nn.SiLU(), nn.Linear(inner, inner))
        self.down, self.shrink = nn.ModuleList(), nn.ModuleList()
        for i, c in enumerate(widths):
            self.down.append(nn.ModuleList([Block(c, c, inner) for _ in range(blocks)]))
            self.shrink.append(nn.Conv2d(c, widths[i + 1], 3, stride=2, padding=1) if i + 1 < len(widths) else nn.Identity())
        self.middle = nn.ModuleList([Attention(widths[-1]) for _ in range(2 * blocks)])
        self.up, self.grow = nn.ModuleList(), nn.ModuleList()
        for i, c in reversed(list(enumerate(widths))):
            self.up.append(nn.ModuleList([Block(2 * c, c, inner) for _ in range(blocks)]))
            self.grow.append(nn.Conv2d(c, widths[i - 1], 3, padding=1) if i else nn.Identity())
        self.last, self.out = nn.GroupNorm(8, widths[0]), nn.Conv2d(widths[0], pixels, 3, padding=1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)
        self.register_buffer("tones", torch.exp(torch.linspace(0, math.log(1000), 32)) * math.pi / 2)

    def forward(self, noisy, t, before, actions):
        """noisy [n, 1, 32, 512], t [n], before [n, images, 32, 512], actions [n, 2 * actions], all in the scale of the network."""
        wave, n = t[:, None] * self.tones, len(noisy)
        e = F.silu(self.time(torch.cat([wave.sin(), wave.cos()], 1)) + self.act(actions))
        x = torch.cat([noisy, before], 1).reshape(n, self.images + 1, 32 // CELL[0], CELL[0], 512 // CELL[1], CELL[1])
        x = self.start(x.permute(0, 1, 3, 5, 2, 4).flatten(1, 3))
        kept, look, coarsest = [], iter(self.middle), len(self.widths) - 1
        for i, (steps, shrink) in enumerate(zip(self.down, self.shrink)):
            x = x + self.place[i]
            for block in steps:
                x = block(x, e)
                if i == coarsest:
                    x = next(look)(x)
                kept.append(x)
            x = shrink(x)
        for i, (steps, grow) in enumerate(zip(self.up, self.grow)):
            for block in steps:
                x = block(torch.cat([x, kept.pop()], 1), e)
                if i == 0:
                    x = next(look)(x)
            x = grow(F.interpolate(x, scale_factor=2, mode="nearest") if i < coarsest else x)
        x = self.out(F.silu(self.last(x)))
        return x.reshape(n, *CELL, 32 // CELL[0], 512 // CELL[1]).permute(0, 3, 1, 4, 2).reshape(n, 1, 32, 512)

    def clean(self, noisy, t, before, actions):
        """Estimate of the next image from a noisy one: noisy = (1 - t) * noise + t * image."""
        share = t[:, None, None, None]
        size = (share ** 2 * SPREAD ** 2 + (1 - share) ** 2).sqrt()
        with torch.autocast(noisy.device.type, dtype=torch.bfloat16, enabled=noisy.device.type == "cuda"):
            out = self(noisy / size, t, before, actions)
        return share * SPREAD ** 2 / size ** 2 * noisy + (1 - share) * SPREAD / size * out.float()

    def next_image(self, before, actions, noise, steps=16):
        """Next images in gray values. before [n, images, 32, 512] in gray values, actions [n, 3, 2], noise [n, 1, 32, 512]. Heun's method."""
        before, actions, x = scaled(before), self.scaled_actions(actions), noise
        times = torch.linspace(0, 1, steps + 1).tolist()
        for t, later in zip(times, times[1:]):
            now = torch.full((len(x),), t, device=x.device)
            speed = (self.clean(x, now, before, actions) - x) / (1 - t)
            ahead = x + (later - t) * speed
            if later < 1:
                again = (self.clean(ahead, torch.full_like(now, later), before, actions) - ahead) / (1 - later)
                ahead = x + (later - t) * (speed + again) / 2
            x = ahead
        return (x * RANGE + GRAY).clamp(0, 255)[:, 0]

    def scaled_actions(self, actions):
        """Physical actions [n, 3, 2], oldest first, as the network receives them."""
        return (actions[:, 3 - self.actions:] / torch.tensor(ACTION, device=actions.device)).flatten(1).float()

    @torch.inference_mode()
    def generate(self, images, past_actions, actions, draw):
        """The function for evaluate_images(model.generate, batch=20): [states, 3, 32, 512], [states, 2, 2], [states, 25, steps, 2] -> [states, 25, steps, 32, 512]."""
        device = self.tones.device
        states, k, steps = actions.shape[:3]
        past = np.broadcast_to(past_actions[:, None], (states, k, 2, 2))
        given = torch.as_tensor(np.concatenate([past, actions], 2), dtype=torch.float32, device=device).flatten(0, 1)
        seen, out = torch.as_tensor(images, device=device).float().repeat_interleave(k, 0), []
        # Other noise for every state and draw, but the same for all actions of a state.
        sources = [torch.Generator().manual_seed(zlib.crc32(x[-1].tobytes()) * 1000 + draw) for x in images]
        for h in range(steps):
            noise = torch.stack([torch.randn((1, 32, 512), generator=g) for g in sources]).to(device).repeat_interleave(k, 0)
            new = self.next_image(seen[:, 3 - self.images:], given[:, h:h + 3], noise).round()
            out.append(new)
            seen = torch.cat([seen[:, 1:], new[:, None]], 1)
        return torch.stack(out, 1).reshape(states, k, steps, 32, 512).cpu().numpy()


def scaled(images):
    return (images.float() - GRAY) / RANGE
