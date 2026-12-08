"""Fast CPU tests: `pytest -q` (about 10-20 s)."""
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ddpm import GaussianDiffusion, UNet
from ddpm.likelihood import calc_bpd_loop, normal_kl
from ddpm.unet import AttentionBlock
from ddpm.data import DeviceLoader
from ddpm.utils import EMA, infer_model_config, load_model

DATA = Path(__file__).parent / "data"


def tiny_unet(**kw):
    return UNet(model_channels=32, channel_mult=(1, 2), num_res_blocks=1, attention_resolutions=(16,), dropout=0.0, **kw)


# ---------------------------------------------------------------- model
def test_unet_matches_reported_checkpoint_layout():
    """Every key and shape of the trained checkpoints (ema_epoch_*.pt) must match, so they load with strict=True."""
    expected = json.loads((DATA / "unet_state_dict_shapes.json").read_text())
    got = {k: list(v.shape) for k, v in UNet(upsample="convtranspose").state_dict().items()}
    assert got == expected


def test_unet_parameter_counts():
    assert sum(p.numel() for p in UNet(upsample="convtranspose").parameters()) == 37_122_563
    assert sum(p.numel() for p in UNet().parameters()) == 35_746_307  # paper: "35.7M"


def test_architecture_is_inferred_from_weights(tmp_path):
    for upsample in ("nearest", "convtranspose"):
        model = tiny_unet(upsample=upsample)
        assert infer_model_config(model.state_dict())["upsample"] == upsample
    # bare state dict (reported-model checkpoints) and train.py's {"ema", "model_config"} format both load
    model = UNet(model_channels=32, channel_mult=(1, 2, 2, 2), upsample="convtranspose")
    torch.save(model.state_dict(), tmp_path / "bare.pt")
    assert load_model(tmp_path / "bare.pt").up_samples[0].__class__ is torch.nn.ConvTranspose2d
    cfg = {"model_channels": 32, "upsample": "nearest"}
    torch.save({"ema": UNet(**cfg).state_dict(), "model_config": cfg}, tmp_path / "ema.pt")
    assert load_model(tmp_path / "ema.pt").model_channels == 32


def test_official_init_starts_at_zero_output():
    """Zero-initialised output conv (official DDPM init): the untrained network predicts eps = 0."""
    model = tiny_unet().eval()
    out = model(torch.randn(2, 3, 32, 32), torch.tensor([3, 700]))
    assert torch.count_nonzero(out) == 0


def test_unet_forward_shape():
    model = tiny_unet().eval()
    x = torch.randn(2, 3, 32, 32)
    assert model(x, torch.tensor([0, 999])).shape == x.shape


def test_attention_matches_reference():
    torch.manual_seed(0)
    block = AttentionBlock(32).eval()
    torch.nn.init.normal_(block.proj_out.weight, std=0.1)  # non-zero so the attention path is actually tested
    x = torch.randn(2, 32, 8, 8)
    B, C, H, W = x.shape
    h = block.norm(x)
    q, k, v = (m(h).view(B, C, H * W) for m in (block.q, block.k, block.v))
    attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * C ** -0.5, dim=-1)
    ref = x + block.proj_out(torch.bmm(v, attn.transpose(1, 2)).view(B, C, H, W))
    torch.testing.assert_close(block(x), ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- diffusion
def test_schedule_endpoints():
    d = GaussianDiffusion.linear(1000)
    assert d.betas[0].item() == pytest.approx(1e-4)
    assert d.betas[-1].item() == pytest.approx(0.02)
    assert d.alphas_cumprod[-1].item() == pytest.approx(4.0e-5, rel=0.1)  # x_T is ~ N(0, I)


def test_posterior_mean_from_true_noise():
    """With the true eps, mu_tilde_t = (x_t - beta_t / sqrt(1 - abar_t) * eps) / sqrt(alpha_t)  (Ho et al., Eq. 10)."""
    d = GaussianDiffusion.linear(1000)
    x0, eps = torch.rand(4, 3, 8, 8) * 2 - 1, torch.randn(4, 3, 8, 8)
    t = torch.tensor([1, 10, 500, 999])
    x_t = d.q_sample(x0, t, eps)
    mean, _, _ = d.q_posterior_mean_variance(d.predict_x0_from_eps(x_t, t, eps), x_t, t)
    beta = d.betas[t].view(-1, 1, 1, 1)
    abar = d.alphas_cumprod[t].view(-1, 1, 1, 1)
    expected = (x_t - beta / (1 - abar).sqrt() * eps) / (1 - beta).sqrt()
    torch.testing.assert_close(mean, expected, atol=1e-4, rtol=1e-4)


def test_training_loss_is_mse_and_backprops():
    d = GaussianDiffusion.linear(100)
    model = tiny_unet()
    loss = d.training_loss(model, torch.rand(2, 3, 32, 32) * 2 - 1)
    loss.backward()
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


def test_fixedlarge_variance():
    d = GaussianDiffusion.linear(1000, var_type="fixedlarge")
    torch.testing.assert_close(d.model_variance, d.betas)
    assert d.model_log_variance[0] == pytest.approx(math.log(d.posterior_variance[1].item()), rel=1e-5)
    small = GaussianDiffusion.linear(1000)
    torch.testing.assert_close(small.model_variance, small.posterior_variance)


def test_ddim_timesteps():
    d = GaussianDiffusion.linear(1000)
    ts = d.ddim_timesteps(20)
    assert len(ts) == 20 and ts[0] == 999 and ts[-1] == 49


class OracleEps(torch.nn.Module):
    """Predicts the noise exactly for data that is all zeros: x_t = sqrt(1 - abar_t) eps."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x, t):
        return x / self.d.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)


def test_samplers_with_oracle_recover_data():
    d = GaussianDiffusion.linear(50)
    oracle = OracleEps(d)
    x = d.sample_ddim(oracle, 3, steps=10, image_size=8)
    assert x.abs().max() < 1e-4
    x = d.sample_ddpm(oracle, 3, image_size=8)
    assert x.shape == (3, 3, 8, 8) and x.abs().max() < 0.05


# ---------------------------------------------------------------- likelihood
def test_normal_kl_zero_for_identical():
    m, lv = torch.randn(5), torch.randn(5)
    torch.testing.assert_close(normal_kl(m, lv, m, lv), torch.zeros(5))


def test_bpd_loop_runs_and_is_positive():
    d = GaussianDiffusion.linear(10)
    x0 = (torch.randint(0, 256, (2, 3, 32, 32)).float() / 127.5) - 1
    total, terms, prior = calc_bpd_loop(d, tiny_unet(), x0)
    assert terms.shape == (2, 10) and prior.shape == (2,)
    assert torch.isfinite(total).all() and (total > 0).all()


def test_bpd_of_uniform_like_decoder_is_about_8_bits():
    """Sanity check on units: a very wide decoder on 8-bit data costs ~8 bits/dim or more."""
    from ddpm.likelihood import discretized_gaussian_log_likelihood
    x = (torch.randint(1, 255, (1000,)).float() / 127.5) - 1
    ll = discretized_gaussian_log_likelihood(x, torch.zeros_like(x), torch.full_like(x, math.log(0.5)))
    bits = (-ll / math.log(2)).mean().item()
    assert 7.5 < bits < 9.5


# ---------------------------------------------------------------- EMA
def test_ema_warmup_schedule():
    ema = EMA(torch.nn.Linear(2, 2), decay=0.9999, warmup=True)
    assert ema.current_decay() == pytest.approx(0.1)
    ema.num_updates = 10**6
    assert ema.current_decay() == 0.9999


def test_ema_update():
    model = torch.nn.Linear(3, 3)
    ema = EMA(model, decay=0.9)
    old = ema.model.weight.clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    torch.testing.assert_close(ema.model.weight, 0.9 * old + 0.1 * model.weight)
    assert not any(p.requires_grad for p in ema.model.parameters())


def test_silu_equals_swish():
    x = torch.randn(100)
    torch.testing.assert_close(F.silu(x), x * torch.sigmoid(x))


def test_device_loader_batches():
    imgs = torch.randint(0, 256, (10, 3, 4, 4), dtype=torch.uint8)
    loader = DeviceLoader(imgs, torch.arange(10), batch_size=4, flip=True, seed=0)
    batches = list(loader)
    assert len(loader) == len(batches) == 2  # drop_last
    for x, y in batches:
        assert x.shape == (4, 3, 4, 4) and x.min() >= -1 and x.max() <= 1
        ref = imgs[y].float() / 127.5 - 1
        assert all(torch.equal(x[i], ref[i]) or torch.equal(x[i], ref[i].flip(-1)) for i in range(4))
    assert len(set(torch.cat([y for _, y in batches]).tolist())) == 8  # no repeats within an epoch


def test_ema_every_n_steps_matches_decay_power():
    model = torch.nn.Linear(3, 3)
    ema = EMA(model, decay=0.9)
    old = ema.model.weight.clone()
    ema.update(model, steps=3)
    torch.testing.assert_close(ema.model.weight, 0.9 ** 3 * old + (1 - 0.9 ** 3) * model.weight)
    assert ema.num_updates == 3
