"""Generate a grid of samples from a trained checkpoint.

    python scripts/sample.py --ckpt checkpoints/ema_epoch_200.pt                    # 20-step DDIM
    python scripts/sample.py --ckpt checkpoints/ema_epoch_200.pt --sampler ddpm     # 1000-step ancestral
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm import GaussianDiffusion  # noqa: E402
from ddpm.utils import get_device, load_model, seed_everything  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="samples.png")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=20, help="DDIM steps")
    p.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity (0 = deterministic)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--var-type", choices=["fixedsmall", "fixedlarge"], default="fixedsmall",
                   help="reverse-process variance: beta_tilde_t (reported results) or beta_t (official CIFAR-10)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    model = load_model(args.ckpt, device)
    diffusion = GaussianDiffusion.linear(var_type=args.var_type).to(device)

    t0 = time.time()
    if args.sampler == "ddim":
        x = diffusion.sample_ddim(model, args.n, steps=args.steps, eta=args.eta)
    else:
        x = diffusion.sample_ddpm(model, args.n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_image((x + 1) / 2, args.out, nrow=int(args.n ** 0.5), padding=2, pad_value=1.0)
    print(f"Saved {args.n} samples to {args.out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
