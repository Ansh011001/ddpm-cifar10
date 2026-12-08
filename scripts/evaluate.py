"""Reproduce the reported numbers: FID over training and the full-T BPD breakdown.

    python scripts/evaluate.py --ckpt-dir checkpoints                       # FID @ 1,5,50,100,200 + BPD @ 200
    python scripts/evaluate.py --ckpt-dir checkpoints --skip-bpd --epochs 200
    python scripts/evaluate.py --ckpt-dir checkpoints --skip-fid --bpd-images 256 --no-clip

FID protocol: --fid-samples images from DDIM (--ddim-steps, eta=0) vs. all 10,000 CIFAR-10 test
images, torchvision Inception-v3 pool features.
BPD protocol: first --bpd-images test images, all T terms, one noise draw per timestep.
Outputs <out-dir>/fid.json, <out-dir>/bpd.json and a readable <out-dir>/results.txt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm import GaussianDiffusion  # noqa: E402
from ddpm.data import load_cifar10_tensor  # noqa: E402
from ddpm.fid import feature_stats, frechet_distance, load_inception  # noqa: E402
from ddpm.likelihood import calc_bpd_loop  # noqa: E402
from ddpm.utils import count_parameters, get_device, load_model  # noqa: E402

BPD_RANGES = {"L0_decoder": (0, 1), "t1_9": (1, 10), "t10_99": (10, 100), "t100_499": (100, 500), "t500_999": (500, None)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--epochs", default="1,5,50,100,200", help="EMA checkpoints for FID")
    p.add_argument("--bpd-epoch", type=int, default=200)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--fid-samples", type=int, default=5000)
    p.add_argument("--ddim-steps", type=int, default=20)
    p.add_argument("--sample-batch", type=int, default=100)
    p.add_argument("--bpd-images", type=int, default=2000)
    p.add_argument("--bpd-batch", type=int, default=125)
    p.add_argument("--no-clip", action="store_true", help="BPD without clipping predicted x0 to [-1, 1]")
    p.add_argument("--skip-fid", action="store_true")
    p.add_argument("--skip-bpd", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--var-type", choices=["fixedsmall", "fixedlarge"], default="fixedsmall",
                   help="reverse-process variance: beta_tilde_t (reported results) or beta_t (official CIFAR-10)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = lambda ep: Path(args.ckpt_dir) / f"ema_epoch_{ep}.pt"  # noqa: E731
    diffusion = GaussianDiffusion.linear(var_type=args.var_type).to(device)
    x_test = load_cifar10_tensor(args.data_dir, train=False)  # [-1, 1], no flips

    log_file = open(out_dir / "results.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    # ------------------------------------------------------------------ FID
    if not args.skip_fid:
        inception = load_inception(device)
        mu_r, sig_r = feature_stats((x_test + 1) / 2, inception, device=device)
        fid = {}
        for ep in [int(e) for e in args.epochs.split(",")]:
            t0 = time.time()
            model = load_model(ckpt(ep), device)
            torch.manual_seed(args.seed)
            fake = torch.cat([
                ((diffusion.sample_ddim(model, args.sample_batch, steps=args.ddim_steps) + 1) / 2).clamp(0, 1).cpu()
                for _ in range(args.fid_samples // args.sample_batch)
            ])
            mu_g, sig_g = feature_stats(fake, inception, device=device)
            fid[ep] = frechet_distance(mu_r, sig_r, mu_g, sig_g)
            log(f"FID epoch {ep:>3}: {fid[ep]:.2f}   ({time.time() - t0:.0f}s)")
            del model
        protocol = (f"{args.fid_samples} DDIM-{args.ddim_steps} samples vs {len(x_test)} CIFAR-10 test images, "
                    "torchvision Inception-v3")
        (out_dir / "fid.json").write_text(json.dumps({"protocol": protocol, "fid": fid}, indent=2))
        del inception
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ BPD
    if not args.skip_bpd:
        model = load_model(ckpt(args.bpd_epoch), device)
        log(f"Parameters: {count_parameters(model):,}")
        torch.manual_seed(args.seed)
        per_img, terms_sum, prior_sum = [], None, 0.0
        t0 = time.time()
        for i in range(0, args.bpd_images, args.bpd_batch):
            xb = x_test[i:min(i + args.bpd_batch, args.bpd_images)].to(device)
            total, terms, prior = calc_bpd_loop(diffusion, model, xb, clip_denoised=not args.no_clip)
            per_img.append(total.cpu())
            s = terms.sum(0).cpu()
            terms_sum = s if terms_sum is None else terms_sum + s
            prior_sum += prior.sum().item()
            done = i + xb.shape[0]
            print(f"  BPD {done}/{args.bpd_images} | running mean {torch.cat(per_img).mean():.4f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        per_img = torch.cat(per_img).double()
        n = per_img.numel()
        mean_terms = (terms_sum / n).double()
        bpd = {"epoch": args.bpd_epoch, "n_images": n, "clip_denoised": not args.no_clip, "var_type": args.var_type,
               "mean": per_img.mean().item(), "std_error": (per_img.std() / n ** 0.5).item()}
        bpd.update({k: mean_terms[a:b].sum().item() for k, (a, b) in BPD_RANGES.items()})
        bpd["prior"] = prior_sum / n
        (out_dir / "bpd.json").write_text(json.dumps(bpd, indent=2))
        log(f"BPD epoch {args.bpd_epoch}, {n} test images: {bpd['mean']:.3f} +/- {bpd['std_error']:.3f} (std. error)")
        for k in (*BPD_RANGES, "prior"):
            log(f"  {k:<11} {bpd[k]:.4f}")

    log_file.close()


if __name__ == "__main__":
    main()
