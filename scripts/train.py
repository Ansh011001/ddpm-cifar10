"""Train the DDPM on CIFAR-10 with L_simple.

Defaults follow the official CIFAR-10 config (hojonathanho/diffusion, scripts/run_cifar.py):
Adam, lr 2e-4 with 5000 linear warm-up steps, batch 128, grad-norm clip 1.0, dropout 0.1,
EMA 0.9999, random flips, nearest-neighbour upsampling (35.7M parameters).

    python scripts/train.py                                  # paper settings, 200 epochs
    python scripts/train.py --channels 64 --epochs 20        # small/fast model, e.g. on a laptop
    python scripts/train.py --resume checkpoints/last.pt

    # settings used for the reported results:
    python scripts/train.py --lr 1e-4 --warmup 0 --upsample convtranspose

Writes to --out-dir:
    last.pt              full state (model, EMA, optimizer, scaler, epoch) for resuming
    ema_epoch_<N>.pt     EMA weights + model config, at --save-epochs and every --save-every epochs
    train_log.csv        mean training loss per epoch
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm import GaussianDiffusion, UNet  # noqa: E402
from ddpm.data import get_device_loader, get_train_loader  # noqa: E402
from ddpm.utils import EMA, count_parameters, get_device, seed_everything  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=5000, help="linear learning-rate warm-up steps")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--ema-warmup", action="store_true",
                   help="ramp EMA decay up from 0 so early checkpoints are usable (not in the paper)")
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--channels", type=int, default=128, help="U-Net base channels (paper: 128)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--upsample", choices=["nearest", "convtranspose"], default="nearest")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto",
                   help="mixed precision. auto: CUDA -> bf16 if supported else fp16; Apple MPS and CPU -> none "
                        "(run scripts/benchmark.py to see whether fp16/bf16 is faster on your Mac)")
    p.add_argument("--loader", choices=["auto", "device", "workers"], default="auto",
                   help="device: keep the dataset on the GPU (fastest); workers: classic DataLoader. auto = device on GPUs")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch 2.x)")
    p.add_argument("--channels-last", action="store_true", help="channels-last memory layout (can be faster)")
    p.add_argument("--ema-every", type=int, default=1, help="update the EMA every N steps (decay^N); 10 is cheaper")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-epochs", default="1,5,50,100,200", help="comma-separated epochs to keep EMA weights for")
    p.add_argument("--save-every", type=int, default=0, help="also keep EMA weights every N epochs (0 = off)")
    p.add_argument("--resume", default=None, help="path to last.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp = args.amp
    if device.type == "cpu":
        amp = "none"
    elif amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)

    model_config = {"model_channels": args.channels, "dropout": args.dropout, "upsample": args.upsample}
    use_device_loader = args.loader == "device" or (args.loader == "auto" and device.type != "cpu")
    loader = (get_device_loader(args.data_dir, args.batch_size, device, seed=args.seed) if use_device_loader
              else get_train_loader(args.data_dir, args.batch_size, args.num_workers))
    diffusion = GaussianDiffusion.linear(args.timesteps).to(device)
    model = UNet(**model_config).to(device)
    mem_fmt = torch.channels_last if args.channels_last else torch.contiguous_format
    model = model.to(memory_format=mem_fmt)
    ema = EMA(model, args.ema_decay, warmup=args.ema_warmup)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # official: lr * min(step / warmup, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / args.warmup, 1.0) if args.warmup > 0 else 1.0)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp == "fp16"))  # fp16 needs loss scaling; bf16 does not

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"], ckpt.get("ema_updates", 0))
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    net = torch.compile(model) if args.compile else model
    save_epochs = {int(e) for e in args.save_epochs.split(",") if e}
    log_path = out_dir / "train_log.csv"
    if start_epoch == 0:
        log_path.write_text("epoch,loss,lr,seconds\n")

    print(f"device={device} amp={amp} loader={'device' if use_device_loader else 'workers'} "
          f"params={count_parameters(model):,} steps/epoch={len(loader)}")
    step = start_epoch * len(loader)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        net.train()
        t0, loss_sum = time.time(), torch.zeros((), device=device)
        for x0, _ in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x0 = x0.to(device, non_blocking=True).contiguous(memory_format=mem_fmt)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = diffusion.training_loss(net, x0)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if step % args.ema_every == 0:
                ema.update(model, steps=args.ema_every)
            loss_sum += loss.detach()  # no .item() in the loop -> no device sync per step

        mean_loss = (loss_sum / len(loader)).item()
        if not torch.isfinite(torch.tensor(mean_loss)):
            sys.exit(f"Loss became {mean_loss} in epoch {epoch}. Resume from the last good state with fp32: "
                     f"python scripts/train.py --resume {out_dir / 'last.pt'} --amp none")
        secs = time.time() - t0
        lr = scheduler.get_last_lr()[0]
        print(f"epoch {epoch:>4} | loss {mean_loss:.5f} | lr {lr:.2e} | {secs:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{mean_loss:.6f}", f"{lr:.3e}", f"{secs:.1f}"])

        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "ema_updates": ema.num_updates,
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "model_config": model_config,
                    "args": vars(args)}, out_dir / "last.pt")
        if epoch in save_epochs or (args.save_every and epoch % args.save_every == 0) or epoch == args.epochs:
            torch.save({"ema": ema.state_dict(), "model_config": model_config, "epoch": epoch},
                       out_dir / f"ema_epoch_{epoch}.pt")


if __name__ == "__main__":
    main()
