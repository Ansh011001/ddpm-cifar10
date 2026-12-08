"""Gaussian diffusion process: forward noising, the L_simple training loss and samplers.

Notation follows Ho et al. (2020):
    q(x_t | x_0)          = N(sqrt(abar_t) x_0, (1 - abar_t) I)
    q(x_{t-1} | x_t, x_0) = N(mu_tilde_t, beta_tilde_t I)
    p(x_{t-1} | x_t)      = N(mu_theta(x_t, t), beta_tilde_t I)       ("fixed small" variance)
Timesteps are 0-indexed here: t = 0..T-1 corresponds to t = 1..T in the paper.
"""
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_beta_schedule(num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)


def extract(a: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    """Pick a[t] for each sample in the batch and reshape to [B, 1, 1, ...] for broadcasting."""
    return a.gather(0, t).reshape(-1, *([1] * (ndim - 1)))


class GaussianDiffusion(nn.Module):
    """Holds all schedule-derived coefficients as (non-persistent) buffers.

    Move it with `.to(device)` together with the model. Coefficients are computed in float64
    and stored in float32.
    """

    def __init__(self, betas: torch.Tensor, var_type: str = "fixedsmall"):
        """var_type sets the reverse-process variance sigma_t^2 (Ho et al., Sec. 3.2):
        "fixedsmall" = beta_tilde_t (posterior variance; used for the reported results) or
        "fixedlarge" = beta_t (used by the official CIFAR-10 config). The paper found both similar."""
        super().__init__()
        if var_type not in ("fixedsmall", "fixedlarge"):
            raise ValueError(f"unknown var_type: {var_type}")
        betas = torch.as_tensor(betas, dtype=torch.float64)
        assert betas.ndim == 1 and (betas > 0).all() and (betas <= 1).all()
        self.num_timesteps = len(betas)
        self.var_type = var_type

        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = torch.cat([abar.new_ones(1), abar[:-1]])
        posterior_variance = betas * (1.0 - abar_prev) / (1.0 - abar)

        coeffs = {
            "betas": betas,
            "alphas_cumprod": abar,
            "alphas_cumprod_prev": abar_prev,
            "sqrt_alphas_cumprod": abar.sqrt(),
            "sqrt_one_minus_alphas_cumprod": (1.0 - abar).sqrt(),
            "sqrt_recip_alphas_cumprod": (1.0 / abar).sqrt(),
            "sqrt_recipm1_alphas_cumprod": (1.0 / abar - 1.0).sqrt(),
            "posterior_variance": posterior_variance,
            # beta_tilde_0 = 0, so the log variance at t=0 is clipped to the t=1 value
            "posterior_log_variance_clipped": torch.log(torch.cat([posterior_variance[1:2], posterior_variance[1:]])),
            "posterior_mean_coef1": betas * abar_prev.sqrt() / (1.0 - abar),
            "posterior_mean_coef2": (1.0 - abar_prev) * alphas.sqrt() / (1.0 - abar),
        }
        if var_type == "fixedsmall":
            coeffs["model_variance"] = posterior_variance
            coeffs["model_log_variance"] = coeffs["posterior_log_variance_clipped"]
        else:  # official: log-variance at t=0 uses beta_tilde_1 "to get a better decoder log likelihood"
            coeffs["model_variance"] = betas
            coeffs["model_log_variance"] = torch.log(torch.cat([posterior_variance[1:2], betas[1:]]))
        for name, value in coeffs.items():
            self.register_buffer(name, value.float(), persistent=False)

    @classmethod
    def linear(cls, num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02,
               var_type: str = "fixedsmall") -> "GaussianDiffusion":
        return cls(linear_beta_schedule(num_timesteps, beta_start, beta_end), var_type)

    @property
    def device(self) -> torch.device:
        return self.betas.device

    def _t(self, i: int, n: int) -> torch.Tensor:
        return torch.full((n,), i, device=self.device, dtype=torch.long)

    # ------------------------------------------------------------------ forward process
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Draw x_t ~ q(x_t | x_0) in closed form."""
        if noise is None:
            noise = torch.randn_like(x0)
        return (extract(self.sqrt_alphas_cumprod, t, x0.ndim) * x0
                + extract(self.sqrt_one_minus_alphas_cumprod, t, x0.ndim) * noise)

    def q_mean_variance(self, x0: torch.Tensor, t: torch.Tensor):
        mean = extract(self.sqrt_alphas_cumprod, t, x0.ndim) * x0
        var = extract(1.0 - self.alphas_cumprod, t, x0.ndim)
        return mean, var, torch.log(var)

    def q_posterior_mean_variance(self, x0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        mean = (extract(self.posterior_mean_coef1, t, x_t.ndim) * x0
                + extract(self.posterior_mean_coef2, t, x_t.ndim) * x_t)
        var = extract(self.posterior_variance, t, x_t.ndim)
        log_var = extract(self.posterior_log_variance_clipped, t, x_t.ndim)
        return mean, var, log_var

    # ------------------------------------------------------------------ training
    def training_loss(self, model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
        """L_simple: E_{t, x_0, eps} || eps - eps_theta(sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps, t) ||^2."""
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    # ------------------------------------------------------------------ reverse process
    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.ndim) * x_t
                - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.ndim) * eps)

    def p_mean_variance(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor, clip_denoised: bool = True):
        """Mean and (fixed) variance of p_theta(x_{t-1} | x_t), via the predicted x_0."""
        x0 = self.predict_x0_from_eps(x_t, t, model(x_t, t))
        if clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)
        mean, _, _ = self.q_posterior_mean_variance(x0, x_t, t)
        var = extract(self.model_variance, t, x_t.ndim)
        log_var = extract(self.model_log_variance, t, x_t.ndim)
        return mean, var, log_var, x0

    @torch.no_grad()
    def sample_ddpm(self, model: nn.Module, n: int, image_size: int = 32, channels: int = 3,
                    callback: Optional[Callable[[int, torch.Tensor], None]] = None) -> torch.Tensor:
        """Ancestral sampling with all T steps. `callback(t, x_t)` is called before each step and
        once more with t = -1 on the final sample, which is handy for visualising the trajectory."""
        model.eval()
        x = torch.randn(n, channels, image_size, image_size, device=self.device)
        for i in reversed(range(self.num_timesteps)):
            if callback is not None:
                callback(i, x)
            mean, var, _, _ = self.p_mean_variance(model, x, self._t(i, n))
            x = mean + var.sqrt() * torch.randn_like(x) if i > 0 else mean
        if callback is not None:
            callback(-1, x)
        return x

    def ddim_timesteps(self, steps: int) -> list:
        """T-1, T-1-k, ..., with k = T // steps (e.g. 999, 949, ..., 49 for T=1000, steps=20)."""
        stride = self.num_timesteps // steps
        return list(range(self.num_timesteps - 1, -1, -stride))

    @torch.no_grad()
    def sample_ddim(self, model: nn.Module, n: int, steps: int = 20, eta: float = 0.0,
                    image_size: int = 32, channels: int = 3) -> torch.Tensor:
        """DDIM sampling (Song et al., 2021) with the same trained eps_theta.

        eta = 0 is deterministic. The final step jumps to abar = 1, i.e. outputs the predicted x_0.
        """
        model.eval()
        stride = self.num_timesteps // steps
        x = torch.randn(n, channels, image_size, image_size, device=self.device)
        for i in self.ddim_timesteps(steps):
            t = self._t(i, n)
            eps = model(x, t)
            x0 = self.predict_x0_from_eps(x, t, eps).clamp(-1.0, 1.0)
            a_t = extract(self.alphas_cumprod, t, x.ndim)
            a_prev = (extract(self.alphas_cumprod, t - stride, x.ndim) if i - stride >= 0
                      else torch.ones_like(a_t))
            sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i > 0:
                x = x + sigma * torch.randn_like(x)
        return x
