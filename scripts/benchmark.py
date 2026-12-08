"""Measure training speed on this machine and pick the fastest settings before a long run.

    python scripts/benchmark.py                      # precision: fp32 vs fp16 vs bf16
    python scripts/benchmark.py --mode tricks        # speed-ups that do not change the result
    python scripts/benchmark.py --channels 64        # small model

Every setting runs real training steps (forward, backward, Adam, EMA) on random data, checks
the loss stays finite, and reports time per epoch and the projected time for the whole run.
Settings that fail on this device are reported and skipped. Nothing is saved.

--mode tricks compares, against plain fp32:
    channels-last   different memory layout for convolutions
    ema-every-10    update the weight average every 10 steps (decay^10) instead of every step
    compile         torch.compile (fuses many small GPU kernels; first steps are slow while it compiles)
    batch-256       for reference only: changes the training recipe (half the steps per epoch)
then times the combination of the tricks that helped.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm import GaussianDiffusion, UNet  # noqa: E402
from ddpm.utils import EMA, count_parameters, get_device  # noqa: E402

N_TRAIN = 50_000


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_cache(device):
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def bench(device, channels, batch, steps, warmup, amp="none", channels_last=False, ema_every=1, compile=False):
    torch.manual_seed(0)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    model = UNet(model_channels=channels).to(device).to(memory_format=fmt)
    ema = EMA(model)
    net = torch.compile(model) if compile else model
    diffusion = GaussianDiffusion.linear().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp == "fp16"))
    x = (torch.rand(batch, 3, 32, 32, device=device) * 2 - 1).contiguous(memory_format=fmt)
    counter = [0]

    def step():
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = diffusion.training_loss(net, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        counter[0] += 1
        if counter[0] % ema_every == 0:
            ema.update(model, steps=ema_every)
        return loss.detach()

    for _ in range(warmup):
        step()
    sync(device)
    t0 = time.perf_counter()
    losses = [step() for _ in range(steps)]
    sync(device)
    sec = (time.perf_counter() - t0) / steps
    ok = bool(torch.isfinite(torch.stack(losses)).all())
    params = count_parameters(model)
    del model, ema, opt, net
    empty_cache(device)
    return sec, ok, params


def fmt_hours(h):
    return f"{h:5.1f} h (≈ {h / 24:.1f} days)" if h >= 24 else f"{h:5.1f} h"


def run(name, device, args, **kw):
    batch = kw.pop("batch", args.batch_size)
    print(f"  {name:<14}", end=" ", flush=True)
    try:
        sec, ok, params = bench(device, args.channels, batch, args.steps,
                                args.warmup + (10 if kw.get("compile") else 0), **kw)
    except Exception as e:  # unsupported on this device, out of memory, compiler error, ...
        print(f"not usable here ({type(e).__name__}: {str(e).splitlines()[0][:70] if str(e) else ''})")
        return None
    epoch_min = sec * (N_TRAIN // batch) / 60
    hours = epoch_min * args.epochs / 60
    print(f"{sec:.3f} s/step   {epoch_min:5.1f} min/epoch   {args.epochs} epochs: {fmt_hours(hours)}"
          + ("" if ok else "   [loss not finite - do not use]"))
    return (epoch_min, params) if ok else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["precision", "tricks"], default="precision")
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--steps", type=int, default=20, help="timed steps per setting")
    p.add_argument("--warmup", type=int, default=5, help="untimed steps first")
    p.add_argument("--amp", default="none", help="precision used in --mode tricks")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    print(f"device={device}  torch={torch.__version__}  channels={args.channels}  batch={args.batch_size}")
    base = f"caffeinate -dims python scripts/train.py --out-dir checkpoints_c{args.channels}"
    if args.channels != 128:
        base += f" --channels {args.channels}"

    if args.mode == "precision":
        res = {}
        for amp in ("none", "fp16", "bf16"):
            r = run({"none": "fp32"}.get(amp, amp), device, args, amp=amp)
            if r:
                res[amp] = r
        if not res:
            return print("No setting worked. Try --batch-size 64.")
        best = min(res, key=lambda a: res[a][0])
        if best != "none" and "none" in res and res[best][0] > 0.95 * res["none"][0]:
            print("\n16-bit gives less than 5% here, so stay with fp32 (safest).")
            best = "none"
        print("\nStart training with:\n  " + base + ("" if best == "none" else f" --amp {best}") + " --save-every 10\n")
        return

    # --mode tricks
    amp = args.amp
    base_r = run("baseline", device, args, amp=amp)
    if not base_r:
        return print("Baseline failed. Try --batch-size 64.")
    tricks = {"channels-last": {"channels_last": True}, "ema-every-10": {"ema_every": 10}, "compile": {"compile": True}}
    flags = {"channels-last": "--channels-last", "ema-every-10": "--ema-every 10", "compile": "--compile"}
    helped = []
    for name, kw in tricks.items():
        r = run(name, device, args, amp=amp, **kw)
        if r and r[0] < 0.97 * base_r[0]:
            helped.append(name)
    run("batch-256", device, args, amp=amp, batch=256)
    print("   (batch-256 is for reference only: it changes the training recipe)")

    if len(helped) > 1:
        kw = {k: v for n in helped for k, v in tricks[n].items()}
        combo = run("combined", device, args, amp=amp, **kw)
        if not combo or combo[0] >= 0.97 * base_r[0]:
            helped = []
    extra = "".join(" " + flags[n] for n in helped) + ("" if amp == "none" else f" --amp {amp}")
    if helped:
        print(f"\nHelpful here: {', '.join(helped)}. Start training with:\n  {base}{extra} --save-every 10\n")
    else:
        print(f"\nNone of the tricks gave more than 3%; plain settings are best:\n  {base} --save-every 10\n")


if __name__ == "__main__":
    main()
