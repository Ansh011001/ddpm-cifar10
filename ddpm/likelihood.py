"""Variational bound in bits per dimension (Ho et al. 2020, Eq. 5 and Sec. 3.3).

    L_vlb = L_T + sum_{t>1} L_{t-1} + L_0
    L_T     = KL(q(x_T | x_0) || N(0, I))                  (prior term, no parameters)
    L_{t-1} = KL(q(x_{t-1} | x_t, x_0) || p_theta(x_{t-1} | x_t))
    L_0     = -log p_theta(x_0 | x_1)                       (discretised Gaussian decoder)

All terms are divided by D * ln 2 to give bits per dimension.
"""
import math

import torch
import torch.nn as nn

from .diffusion import GaussianDiffusion


def normal_kl(mean1, logvar1, mean2, logvar2):
    """KL(N(mean1, exp(logvar1)) || N(mean2, exp(logvar2))), elementwise."""
    return 0.5 * (logvar2 - logvar1 + (torch.exp(logvar1) + (mean1 - mean2) ** 2) * torch.exp(-logvar2) - 1.0)


def approx_standard_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def discretized_gaussian_log_likelihood(x, means, log_scales):
    """Log-likelihood of 8-bit pixels (scaled to [-1, 1]) under a Gaussian integrated over
    each pixel's bin of width 2/255; the two edge bins extend to -inf / +inf."""
    centered = x - means
    inv_std = torch.exp(-log_scales)
    cdf_plus = approx_standard_normal_cdf(inv_std * (centered + 1.0 / 255.0))
    cdf_min = approx_standard_normal_cdf(inv_std * (centered - 1.0 / 255.0))
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    log_cdf_delta = torch.log((cdf_plus - cdf_min).clamp(min=1e-12))
    return torch.where(x < -0.999, log_cdf_plus,
                       torch.where(x > 0.999, log_one_minus_cdf_min, log_cdf_delta))


def mean_flat(x):
    return x.flatten(1).mean(dim=1)


def vb_terms_bpd(diffusion: GaussianDiffusion, model: nn.Module, x0, x_t, t, clip_denoised: bool = True):
    """L_{t-1} for t > 0 and L_0 for t == 0, in bits/dim. Shape [B]."""
    true_mean, _, true_log_var = diffusion.q_posterior_mean_variance(x0, x_t, t)
    model_mean, _, model_log_var, _ = diffusion.p_mean_variance(model, x_t, t, clip_denoised)
    kl = mean_flat(normal_kl(true_mean, true_log_var, model_mean, model_log_var)) / math.log(2.0)
    nll = -mean_flat(discretized_gaussian_log_likelihood(x0, model_mean, 0.5 * model_log_var)) / math.log(2.0)
    return torch.where(t == 0, nll, kl)


def prior_bpd(diffusion: GaussianDiffusion, x0):
    """L_T = KL(q(x_T | x_0) || N(0, I)) in bits/dim. Shape [B]."""
    t = torch.full((x0.shape[0],), diffusion.num_timesteps - 1, device=x0.device, dtype=torch.long)
    mean, _, log_var = diffusion.q_mean_variance(x0, t)
    zeros = torch.zeros_like(mean)
    return mean_flat(normal_kl(mean, log_var, zeros, zeros)) / math.log(2.0)


@torch.no_grad()
def calc_bpd_loop(diffusion: GaussianDiffusion, model: nn.Module, x0, clip_denoised: bool = True):
    """Full T-term bound, one noise draw per timestep.

    Returns (total_bpd [B], terms_bpd [B, T], prior_bpd [B]). Costs T network evaluations per batch.
    """
    model.eval()
    B, T = x0.shape[0], diffusion.num_timesteps
    terms = torch.zeros(B, T, device=x0.device)
    for i in reversed(range(T)):
        t = torch.full((B,), i, device=x0.device, dtype=torch.long)
        terms[:, i] = vb_terms_bpd(diffusion, model, x0, diffusion.q_sample(x0, t), t, clip_denoised)
    prior = prior_bpd(diffusion, x0)
    return terms.sum(dim=1) + prior, terms, prior
