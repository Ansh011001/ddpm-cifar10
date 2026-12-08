# Denoising Diffusion Probabilistic Models on CIFAR-10

A from-scratch PyTorch implementation of **DDPM** ([Ho, Jain & Abbeel, NeurIPS 2020](https://arxiv.org/abs/2006.11239)): the 35.7M-parameter U-Net, the noise-prediction objective, ancestral and DDIM samplers, and a full variational-bound evaluator in bits/dim. I didn't use any diffusion library. The model was trained for 200 epochs on CIFAR-10 with the paper's official settings and evaluated with FID and negative log-likelihood (NLL).

<p align="center">
  <img src="assets/samples.png" width="420" alt="64 unconditional CIFAR-10 samples"><br>
  <em>Unconditional samples from the epoch-200 EMA model, generated from pure noise (1000-step ancestral sampling).</em>
</p>

## Results

| | Parameters | Training steps | NLL (test, bits/dim) ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| **This implementation, official settings** | 35.7M | 78k (200 epochs) | **3.80 ± 0.01** | **22.02**¹ |
| This implementation, first run² | 37.1M | 78k (200 epochs) | 3.81 ± 0.01 | 22.97¹ |
| Ho et al. (2020), L<sub>simple</sub> | 35.7M | 800k | ≤ 3.75 | 3.17 (train) / 5.24 (test) |

With about **10× less training**, the likelihood is within 0.05 bits/dim of the paper's result.
¹ FID uses 5,000 samples from 20-step DDIM vs. the 10,000 CIFAR-10 test images, scored with torchvision's Inception-v3. The paper uses 50k samples from 1000-step sampling and the TF-Inception network. FID is biased upward with fewer samples, so treat our FID as a trend rather than a like-for-like comparison with the paper. Both of our runs use the same protocol and can be compared directly.
² Earlier run: lr 1e-4 without warm-up and transposed-convolution upsampling (see [Training setup](#training-setup)).

**FID over training** (EMA weights, same protocol):

| Epoch | 1 | 5 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|
| Official settings | 449.5 | 269.9 | 356.6 | 67.9 | **22.02** |
| First run | 359.7 | 395.8 | 170.6 | 39.6 | 22.97 |

FID was still falling steeply at epoch 200, so longer training would likely help. The early values mostly measure the EMA, not the network: with decay 0.9999 the average remembers about 10,000 steps, so at epoch 50 (19.5k steps) about 14% of it is still the random initialization, and averaging weights of a trained and an untrained network gives a broken network rather than a half-trained one. The official run's higher learning rate moves the weights further from the initialization, which makes this blend worse mid-training. By epoch 200 the initialization's share is below 0.05%. `--ema-warmup` avoids the effect.

**Where the bits come from** (epoch 200, 2,000 test images):

| Term | L<sub>0</sub> (decoder) | t = 1–9 | t = 10–99 | t = 100–499 | t = 500–999 | Prior L<sub>T</sub> | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| bits/dim | 2.001 | 1.153 | 0.533 | 0.110 | 0.008 | <0.001 | **3.80** |

More than 80% of the NLL comes from the last ~10 denoising steps, i.e. imperceptible pixel-level detail. L<sub>simple</sub> deliberately down-weights these steps, which is why DDPMs trade some likelihood for sample quality.

Raw numbers: [`results/`](results/) (first run: [`results/original_run/`](results/original_run/)).

## How it works

<p align="center"><img src="assets/forward_process.png" width="560" alt="forward process"></p>

**Forward process** (fixed): Gaussian noise is added over T = 1000 steps with a linear β schedule (1e-4 → 0.02). Any noise level can be sampled in closed form:
`x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε`, with `ε ~ N(0, I)`.

**Training**: the U-Net `ε_θ(x_t, t)` learns to predict the noise. The loss is
`L_simple = E_{t, x_0, ε} ‖ε − ε_θ(x_t, t)‖²`, the reweighted variational bound from the paper.

<p align="center"><img src="assets/reverse_process.png" width="560" alt="reverse process"></p>

**Sampling**: start from pure noise and run the learned reverse chain `p_θ(x_{t−1} | x_t)`, using either all 1000 ancestral steps or 20 deterministic [DDIM](https://arxiv.org/abs/2010.02502) steps (50× faster, used for FID).

**Evaluation**: NLL is the full T-term variational bound with a discretized Gaussian decoder for 8-bit pixels (`ddpm/likelihood.py`). FID is computed from Inception-v3 pool features (`ddpm/fid.py`).

### Architecture

| Component | Setting |
|---|---|
| Parameters | 35,746,307 (paper: 35.7M); the first run used transposed-conv upsampling (37,122,563) |
| Channels per resolution | 128, 256, 256, 256 at 32², 16², 8², 4² |
| Residual blocks | 2 per resolution (encoder), 3 (decoder), GroupNorm(32) + SiLU, dropout 0.1 |
| Self-attention | at 16×16 and in the bottleneck (fused `scaled_dot_product_attention`) |
| Timestep conditioning | sinusoidal embedding → 2-layer MLP (512-d), added in every residual block |

### Training setup

The headline model uses the official CIFAR-10 settings (see [Alignment with the paper](#alignment-with-the-paper-and-official-code)): Adam with lr 2e-4 and a 5,000-step linear warm-up, batch 128, 200 epochs (78,000 steps), gradient clipping at 1.0, EMA decay 0.9999, dropout 0.1 and random horizontal flips. It trained in **9.8 hours on a single NVIDIA RTX 4060 laptop GPU** (bf16 mixed precision, about 176 s per epoch).

The first run used lr 1e-4 without warm-up, transposed-convolution upsampling and fp16 mixed precision, on one NVIDIA A100 (Google Colab): `python scripts/train.py --lr 1e-4 --warmup 0 --upsample convtranspose`.

<p align="center"><img src="assets/training_loss.png" width="560" alt="training loss"><br>
<em>Mean training loss per epoch (log scale), official-settings run.</em></p>

## Repository structure

```
ddpm/
  unet.py          U-Net noise predictor
  diffusion.py     schedule, forward process, L_simple, DDPM + DDIM samplers
  likelihood.py    variational bound / bits-per-dim
  fid.py           Frechet Inception Distance
  data.py          CIFAR-10 loaders
  utils.py         EMA, checkpoint loading, device / seeding
scripts/
  train.py         training (AMP, EMA, resumable, optional torch.compile)
  sample.py        sample grid from a checkpoint
  evaluate.py      reproduces every number above
  benchmark.py     measures training speed and picks the fastest settings
  make_figures.py  reproduces the figures in assets/
  plot_training_loss.py
notebooks/
  colab_quickstart.ipynb
tests/             fast CPU unit tests (pytest)
assets/            figures used in this README
results/           fid.json, bpd.json, results.txt, train_log.csv (first run in original_run/)
```

## Quickstart

```bash
git clone https://github.com/Ansh011001/ddpm-cifar10.git
cd ddpm-cifar10
pip install -r requirements.txt
pytest -q
```

The tests take a few seconds on CPU.

Or open `notebooks/colab_quickstart.ipynb` in Google Colab.

**Train** (CIFAR-10 downloads automatically to `data/`):
```bash
python scripts/train.py
python scripts/train.py --compile
python scripts/train.py --resume checkpoints/last.pt
python scripts/train.py --lr 1e-4 --warmup 0 --upsample convtranspose
```

The lines above, in order: a full 200-epoch run with the official settings; the same, faster on CUDA with `torch.compile`; resuming an interrupted run; and the settings of the first run.

**Sample:**
```bash
python scripts/sample.py --ckpt checkpoints/ema_epoch_200.pt
python scripts/sample.py --ckpt checkpoints/ema_epoch_200.pt --sampler ddpm
```

The first uses 20-step DDIM; the second uses all 1000 ancestral steps.

**Evaluate / reproduce the tables and figures:**
```bash
python scripts/evaluate.py --ckpt-dir checkpoints
python scripts/make_figures.py --ckpt checkpoints/ema_epoch_200.pt
```

### Running on a Mac (Apple Silicon)

Everything runs on the Apple GPU (MPS); `--device auto` picks it, and the whole training set is kept in GPU memory so there is no data-loading overhead. First measure which precision is fastest on your machine; the script prints the projected training time and the exact command to start:

```bash
python scripts/benchmark.py
python scripts/benchmark.py --mode tricks
python scripts/benchmark.py --channels 64
```

The first compares 32- and 16-bit precision; the second tests speed-ups that do not change the result (`--compile`, `--channels-last`, `--ema-every 10`).

Long runs can be interrupted and resumed (`--resume <out-dir>/last.pt`). Run them under `caffeinate` so the Mac does not sleep. For a quick look at the whole pipeline, train a small model for a few epochs:

```bash
python scripts/train.py --channels 64 --epochs 5 --ema-warmup
python scripts/sample.py --ckpt checkpoints/ema_epoch_5.pt --n 16
```

## Alignment with the paper and official code

Checked against the paper and the [official TensorFlow implementation](https://github.com/hojonathanho/diffusion):

| | Official (`run_cifar.py`) | This repo |
|---|---|---|
| Learning rate | 2e-4, 5,000-step linear warm-up | same (`--lr`, `--warmup`) |
| Weight init | Xavier-uniform; zero init on the last conv of each residual branch, attention output and network output | same: every block starts as the identity |
| Upsampling | nearest-neighbour ×2 + 3×3 conv (35.7M params) | same (`--upsample nearest`); transposed conv available for the first run's checkpoints |
| Reverse variance σ²ₜ | β<sub>t</sub> (`fixedlarge`) | `--var-type fixedlarge` or β̃<sub>t</sub> (`fixedsmall`, the default, used for the reported results); the paper found both similar |
| Loss, schedule, T, batch, dropout, clip, EMA, flips | ε-MSE, linear 1e-4→0.02, 1000, 128, 0.1, 1.0, 0.9999, yes | same |
| Coefficients | float64 | computed in float64, stored as float32 |

The checkpoint loader detects which architecture a checkpoint uses, so old and new weights both load.

## Implementation notes

- **Evaluation correctness.** Inception-v3 inputs are rescaled to the [−1, 1] range its weights expect. The DDIM schedule starts at t = 999 (pure noise) and ends with a full step to x̂₀. Test images are never augmented.
- **Performance.** Training set kept on the GPU (no data-loader overhead), fused SDPA attention, bf16/fp16 autocast on CUDA and Apple MPS, multi-tensor (`_foreach`) EMA updates, no per-step host sync in the training loop, an optional `torch.compile`, and a vectorized test-set loader.
- **Early checkpoints.** `--ema-warmup` ramps the EMA decay up from 0, so checkpoints from early in training are meaningful (see the FID-over-training table). This is off by default to match the paper.
- **Checkpoint compatibility.** The tests verify that every parameter name and shape matches the trained checkpoints, so they load with `strict=True`.

## Limitations

- About 78k training steps vs. 800k in the paper; FID was still improving when training stopped.
- The FID protocol differs from the paper (see the footnote above), so absolute FID is not directly comparable.
- NLL is estimated on 2,000 of the 10,000 test images, with one noise draw per timestep, from a single training run per configuration.

## Authors

Ansh Datir, Jayesh Kasbe, Mithil Kadam. Course project for *MSDS 534: Statistical Learning for Data Science* (Fall 2025).

## References

- J. Ho, A. Jain, P. Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502). ICLR 2021.
- M. Heusel et al. [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500) (FID). NeurIPS 2017.
- A. Krizhevsky. [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf) (CIFAR-10). 2009.
