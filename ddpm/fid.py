"""Frechet Inception Distance with torchvision's Inception-v3 (2048-d pool features).

FID = ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^{1/2})

Note: torchvision's ImageNet weights differ slightly from the TF-Inception network used in
most papers, so absolute values are not directly comparable to published FIDs.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from tqdm import tqdm
from torchvision.models import Inception_V3_Weights, inception_v3


def load_inception(device) -> torch.nn.Module:
    net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False, aux_logits=True)
    net.fc = torch.nn.Identity()  # keep the 2048-d pooled features
    return net.to(device).eval()


@torch.no_grad()
def inception_features(imgs: torch.Tensor, net: torch.nn.Module, batch_size: int = 100, device="cuda") -> np.ndarray:
    """imgs: [N, 3, H, W] in [0, 1]. Returns [N, 2048] float64 features."""
    feats = []
    for i in tqdm(range(0, len(imgs), batch_size), desc="Inception features", leave=False):
        x = imgs[i:i + batch_size].to(device).clamp(0, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        feats.append(net(x * 2 - 1).cpu().double().numpy())  # weights expect [-1, 1]; float64 on CPU (MPS has no float64)
    return np.concatenate(feats)


def feature_stats(imgs: torch.Tensor, net: torch.nn.Module, batch_size: int = 100, device="cuda"):
    acts = inception_features(imgs, net, batch_size, device)
    return acts.mean(axis=0), np.cov(acts, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    covmean = np.real(covmean)
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def calculate_fid(real: torch.Tensor, fake: torch.Tensor, device="cuda", batch_size: int = 100) -> float:
    """Convenience wrapper; both inputs in [0, 1]."""
    net = load_inception(device)
    mu_r, s_r = feature_stats(real, net, batch_size, device)
    mu_g, s_g = feature_stats(fake, net, batch_size, device)
    return frechet_distance(mu_r, s_r, mu_g, s_g)
