"""Regenerate the figures in assets/ from a trained checkpoint.

    python scripts/make_figures.py --ckpt checkpoints/ema_epoch_200.pt

Writes (PNG, plus PDF with --pdf):
    forward_process.png   q(x_t | x_0) on 6 CIFAR-10 test images
    reverse_process.png   6 samples, read left to right from pure noise to the final image
    samples.png           8x8 grid, 1000-step ancestral sampling
Fixed seed, so reruns give the same figures (up to GPU nondeterminism).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torchvision.utils import make_grid  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm import GaussianDiffusion  # noqa: E402
from ddpm.data import load_cifar10_tensor  # noqa: E402
from ddpm.utils import get_device, load_model, seed_everything  # noqa: E402

SHOW_T = [999, 750, 500, 250, 100, 50, 0]


def to_img(x):
    return ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()


def save(fig, out_dir, name, pdf):
    for ext in ("png", "pdf") if pdf else ("png",):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_dir / f"{name}.png")


def grid_figure(rows, col_labels, row_label):
    n_r, n_c = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.3 * n_c, 1.3 * n_r))
    for i in range(n_r):
        for j in range(n_c):
            ax = axes[i, j]
            ax.imshow(to_img(rows[i][j]), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(col_labels[j], fontsize=9)
    fig.supylabel(row_label, fontsize=9)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", default="assets")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--pdf", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--var-type", choices=["fixedsmall", "fixedlarge"], default="fixedsmall",
                   help="reverse-process variance: beta_tilde_t (reported results) or beta_t (official CIFAR-10)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diffusion = GaussianDiffusion.linear(var_type=args.var_type).to(device)
    model = load_model(args.ckpt, device)

    # 1. forward process
    x0 = load_cifar10_tensor(args.data_dir, train=False, n=6).to(device)
    eps = torch.randn_like(x0)
    fwd_t = SHOW_T[::-1]
    cols = [diffusion.q_sample(x0, torch.full((6,), t, device=device), eps) for t in fwd_t]
    fig = grid_figure([[c[i] for c in cols] for i in range(6)], [f"t = {t}" for t in fwd_t], "test image")
    save(fig, out_dir, "forward_process", args.pdf)

    # 2. reverse process + 3. sample grid (one 1000-step ancestral run)
    snaps = {}

    def keep(t, x):
        if t in SHOW_T and t > 0:
            snaps[t] = x[:6].clone()  # x_t before the step t -> t-1
        elif t == -1:
            snaps[0] = x[:6].clone()  # final sample

    final = diffusion.sample_ddpm(model, 64, callback=keep)
    fig = grid_figure([[snaps[t][i] for t in SHOW_T] for i in range(6)], [f"t = {t}" for t in SHOW_T], "sample")
    save(fig, out_dir, "reverse_process", args.pdf)

    grid = make_grid(((final.clamp(-1, 1) + 1) / 2).cpu(), nrow=8, padding=2, pad_value=1.0)
    fig = plt.figure(figsize=(6, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
    plt.axis("off")
    save(fig, out_dir, "samples", args.pdf)


if __name__ == "__main__":
    main()
