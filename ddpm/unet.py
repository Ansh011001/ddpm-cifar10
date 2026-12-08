"""U-Net noise predictor eps_theta(x_t, t), following Ho et al. (2020), Appendix B, and the
official implementation (github.com/hojonathanho/diffusion, diffusion_tf/models/unet.py).

Two upsampling variants:
    upsample="nearest"         2x nearest-neighbour + 3x3 conv, as in the official code
                               (35,746,307 parameters, the paper's "35.7M"). Default for new runs.
    upsample="convtranspose"   4x4 stride-2 transposed conv (37,122,563 parameters). This is what
                               the reported model was trained with.
Module and parameter names match that model's checkpoints, so they load with strict=True;
`ddpm.utils.load_model` picks the right variant automatically.

Initialisation follows the official code: Xavier-uniform (fan_avg) weights, zero biases, and
zero-initialised last conv of every residual branch, attention output and network output, so
each block starts as the identity and the initial noise prediction is 0.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep embedding (Transformer-style). timesteps: [B] -> [B, dim]."""
    half_dim = dim // 2
    exponent = -math.log(10000.0) / (half_dim - 1)
    freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * exponent)
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def normalization(num_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=num_channels)


class ResidualBlock(nn.Module):
    """GroupNorm -> SiLU -> Conv, add timestep embedding, GroupNorm -> SiLU -> Dropout -> Conv, plus skip."""

    def __init__(self, in_channels: int, out_channels: int, temb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = normalization(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_channels)
        self.norm2 = normalization(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention with a residual connection.

    Uses F.scaled_dot_product_attention (fused / FlashAttention kernels on supported GPUs);
    numerically equivalent to softmax(q^T k / sqrt(C)) v.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.norm = normalization(channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = (proj(h).flatten(2).transpose(1, 2) for proj in (self.q, self.k, self.v))  # [B, HW, C]
        out = F.scaled_dot_product_attention(q, k, v)  # default scale = 1/sqrt(C)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj_out(out)


class Upsample(nn.Module):
    """2x nearest-neighbour upsampling followed by a 3x3 conv (official DDPM)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 128,
        out_channels: int = 3,
        num_res_blocks: int = 2,
        channel_mult=(1, 2, 2, 2),
        attention_resolutions=(16,),
        dropout: float = 0.1,
        image_size: int = 32,
        upsample: str = "nearest",
    ):
        super().__init__()
        if upsample not in ("nearest", "convtranspose"):
            raise ValueError(f"unknown upsample: {upsample}")
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.channel_mult = tuple(channel_mult)
        self.attention_resolutions = set(attention_resolutions)

        temb_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, temb_dim),
            nn.SiLU(),
            nn.Linear(temb_dim, temb_dim),
        )
        self.input_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)

        # ---- encoder ----
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch, res = model_channels, image_size
        skip_channels = [ch]
        for level, mult in enumerate(self.channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(nn.ModuleDict({
                    "res": ResidualBlock(ch, out_ch, temb_dim, dropout),
                    "attn": AttentionBlock(out_ch) if res in self.attention_resolutions else None,
                }))
                ch = out_ch
                skip_channels.append(ch)
            if level != len(self.channel_mult) - 1:
                self.down_samples.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                res //= 2
                skip_channels.append(ch)
            else:
                self.down_samples.append(None)

        # ---- bottleneck ----
        self.middle_block1 = ResidualBlock(ch, ch, temb_dim, dropout)
        self.middle_attn = AttentionBlock(ch)
        self.middle_block2 = ResidualBlock(ch, ch, temb_dim, dropout)

        # ---- decoder ----
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for level, mult in reversed(list(enumerate(self.channel_mult))):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(nn.ModuleDict({
                    "res": ResidualBlock(ch + skip_channels.pop(), out_ch, temb_dim, dropout),
                    "attn": AttentionBlock(out_ch) if res in self.attention_resolutions else None,
                }))
                ch = out_ch
            if level != 0:
                self.up_samples.append(Upsample(ch) if upsample == "nearest"
                                       else nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))
                res *= 2
            else:
                self.up_samples.append(None)

        self.out_norm = normalization(ch)
        self.out_conv = nn.Conv2d(ch, out_channels, 3, padding=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Official DDPM init: variance_scaling(fan_avg, uniform) == Xavier-uniform, zero biases,
        and zero init (init_scale=0) for conv2 in residual blocks, attention proj_out and out_conv."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        zero_init = [self.out_conv]
        zero_init += [m.conv2 for m in self.modules() if isinstance(m, ResidualBlock)]
        zero_init += [m.proj_out for m in self.modules() if isinstance(m, AttentionBlock)]
        for m in zero_init:
            nn.init.zeros_(m.weight)

    @staticmethod
    def _run_block(block: nn.ModuleDict, h: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = block["res"](h, temb)
        return block["attn"](h) if block["attn"] is not None else h

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_embed(get_timestep_embedding(t, self.model_channels))

        h = self.input_conv(x)
        hs = [h]
        blocks = iter(self.down_blocks)
        for downsample in self.down_samples:
            for _ in range(self.num_res_blocks):
                h = self._run_block(next(blocks), h, temb)
                hs.append(h)
            if downsample is not None:
                h = downsample(h)
                hs.append(h)

        h = self.middle_block2(self.middle_attn(self.middle_block1(h, temb)), temb)

        blocks = iter(self.up_blocks)
        for upsample in self.up_samples:
            for _ in range(self.num_res_blocks + 1):
                h = self._run_block(next(blocks), torch.cat([h, hs.pop()], dim=1), temb)
            if upsample is not None:
                h = upsample(h)

        return self.out_conv(F.silu(self.out_norm(h)))
