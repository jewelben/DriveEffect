"""The four example models: LeWorldModel (Maes et al., 2026) trained on our images.

The blocks of the predictor, the action encoder and the projections follow https://github.com/lucas-maes/le-wm (MIT license, see
LICENSE-le-wm). The image encoder is a small vision transformer written out here, so PyTorch and safetensors are the only requirements.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .simulator import REFERENCE, REFERENCE_IMAGES, data_file

DIM = 192


class ImageBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(DIM, eps=1e-12), nn.LayerNorm(DIM, eps=1e-12)
        self.q, self.k, self.v, self.out = (nn.Linear(DIM, DIM) for _ in range(4))
        self.up, self.down = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, x):
        z = self.norm1(x)
        q, k, v = (f(z).unflatten(-1, (3, 64)).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class ImageEncoder(nn.Module):
    """Images of 32 x 512 in patches of 8 x 8. The latent is the first token."""

    def __init__(self):
        super().__init__()
        self.cls, self.position = nn.Parameter(torch.zeros(1, 1, DIM)), nn.Parameter(torch.zeros(1, 257, DIM))
        self.patch = nn.Conv2d(3, DIM, 8, 8)
        self.blocks = nn.ModuleList(ImageBlock() for _ in range(12))
        self.norm = nn.LayerNorm(DIM, eps=1e-12)

    def forward(self, x):
        x = torch.cat((self.cls.expand(len(x), -1, -1), self.patch(x).flatten(2).transpose(1, 2)), 1) + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.to_qkv, self.to_out = nn.Linear(DIM, 3 * 1024, bias=False), nn.Sequential(nn.Linear(1024, DIM))

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (16, 64)).transpose(1, 2) for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        return self.to_out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2048), nn.GELU(), nn.Identity(), nn.Linear(2048, DIM))

    def forward(self, x):
        return self.net(x)


class PredictorBlock(nn.Module):
    """The action scales and shifts the latents."""

    def __init__(self):
        super().__init__()
        self.attn, self.mlp = Attention(), FeedForward()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(DIM, 6 * DIM))

    def forward(self, x, action):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(action).chunk(6, -1)
        x = x + gate1 * self.attn(F.layer_norm(x, (DIM,), eps=1e-6) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(F.layer_norm(x, (DIM,), eps=1e-6) * (1 + scale2) + shift2)


class Predictor(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, frames, DIM))
        self.transformer = nn.ModuleDict({"layers": nn.ModuleList(PredictorBlock() for _ in range(6)), "norm": nn.LayerNorm(DIM)})

    def forward(self, x, action):
        x = x + self.pos_embedding
        for block in self.transformer["layers"]:
            x = block(x, action)
        return self.transformer["norm"](x)


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv1d(2, 10, 1)
        self.embed = nn.Sequential(nn.Linear(10, 4 * DIM), nn.SiLU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        return self.embed(self.patch_embed(x.transpose(1, 2)).transpose(1, 2))


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, DIM))

    def forward(self, x):
        return self.net(x)


class LeWorldModel(nn.Module):
    """frames: how many images the predictor receives, 1 or 3 (with the actions between them)."""

    def __init__(self, frames, device="cpu"):
        super().__init__()
        self.frames, self.device = frames, device
        self.encoder, self.projector, self.pred_proj = ImageEncoder(), Projection(), Projection()
        self.action_encoder, self.predictor = ActionEncoder(), Predictor(frames)
        self.to(device).eval()

    @torch.inference_mode()
    def encode(self, images):
        x = torch.as_tensor(images, device=self.device).float()[:, None].expand(-1, 3, -1, -1) / 255
        mean, std = (x.new_tensor(v).view(3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        return self.projector(self.encoder((x - mean) / std)).cpu().numpy()

    @torch.inference_mode()
    def imagine(self, images, past_actions, actions):
        n, tensor = len(actions), lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        z = tensor(self.encode(images[-self.frames:])).expand(n, -1, -1)
        recent = tensor(past_actions)[len(past_actions) - (self.frames - 1):].expand(n, -1, -1)
        imagined = []
        for action in tensor(actions).unbind(1):  # each imagined latent becomes the current one of the next step
            used = torch.cat((recent, action[:, None]), 1)
            z = torch.cat((z[:, 1:], self.pred_proj(self.predictor(z, self.action_encoder(used))[:, -1])[:, None]), 1)
            recent = used[:, 1:]
            imagined.append(z[:, -1])
        return torch.stack(imagined, 1).cpu().numpy()


def example_model(name, data=None, device="cpu"):
    """A trained model: one of REFERENCE for evaluate, or one of REFERENCE_IMAGES for evaluate_images(model.generate, batch=20)."""
    from safetensors.torch import load_file
    if name in REFERENCE_IMAGES:
        from .image_model import ImageModel
        model = ImageModel(3, 3) if name.endswith("three-frames") else ImageModel(1, 1)
        model.load_state_dict(load_file(data_file(f"models/{name}.safetensors", data)))
        return model.to(device).eval()
    if name not in REFERENCE:
        raise ValueError(f"name must be one of {[*REFERENCE, *REFERENCE_IMAGES]}")
    model = LeWorldModel(3 if name.endswith("three-frames") else 1, device)
    model.load_state_dict(load_file(data_file(f"models/{name}.safetensors", data)))
    return model
