"""Small helpers: device selection, seeding, EMA and checkpoint loading."""
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .unet import UNet


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    """Exponential moving average of model weights: theta_ema <- d * theta_ema + (1 - d) * theta.

    With warmup=True the decay ramps up as min(decay, (1 + n) / (10 + n)) over the first updates
    (as in TF's ExponentialMovingAverage with num_updates). Without it, a 0.9999 EMA still mostly
    holds the random initialisation for the first ~10k steps, which makes early checkpoints useless.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, warmup: bool = False):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module, steps: int = 1) -> None:
        """Call once per optimizer step, or once every `steps` steps (decay is raised to that power,
        which gives almost the same average for a fraction of the cost)."""
        d = self.current_decay() ** steps
        self.num_updates += steps
        ema_params = list(self.model.parameters())
        params = [p.detach() for p in model.parameters()]
        torch._foreach_mul_(ema_params, d)                     # fused multi-tensor ops,
        torch._foreach_add_(ema_params, params, alpha=1.0 - d)  # one kernel per group
        for b_ema, b in zip(self.model.buffers(), model.buffers()):
            b_ema.copy_(b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state, num_updates: int = 0):
        self.model.load_state_dict(state)
        self.num_updates = num_updates


def infer_model_config(state_dict) -> dict:
    """Recover UNet constructor arguments from a bare state dict (older checkpoints)."""
    return {
        "model_channels": state_dict["input_conv.weight"].shape[0],
        "upsample": "nearest" if "up_samples.0.conv.weight" in state_dict else "convtranspose",
    }


def load_model(ckpt_path, device="cpu", use_ema: bool = True) -> UNet:
    """Load a UNet from any checkpoint this project produces:
    - bare EMA state dict (checkpoints of the reported model),
    - ``{"ema": ..., "model_config": ...}`` written by ``scripts/train.py``,
    - full training state ``last.pt``.
    The architecture variant is read from the checkpoint, or inferred from its weights."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    config = {}
    if isinstance(ckpt, dict) and "ema" in ckpt:
        config = ckpt.get("model_config", {})
        state = ckpt["ema"] if use_ema else ckpt["model"]
    else:
        state = ckpt
    model = UNet(**(config or infer_model_config(state)))
    model.load_state_dict(state)
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
