"""Plot the training loss curve from a CSV with columns `epoch` and a loss column.

    python scripts/plot_training_loss.py results/train_log.csv assets/training_loss.png

Uses a log scale so the slow improvement after the first few epochs is visible. Noisy
per-batch logs (column `last_batch_loss`) get a moving average on top.
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(csv_path, out_path, window=9):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    loss_col = next(c for c in rows[0] if "loss" in c)
    epochs = np.array([int(r["epoch"]) for r in rows])
    loss = np.array([float(r[loss_col]) for r in rows])
    noisy = loss_col == "last_batch_loss"

    fig, ax = plt.subplots(figsize=(7, 3.6))
    if noisy:
        smooth = np.convolve(np.pad(loss, window // 2, mode="edge"), np.ones(window) / window, mode="valid")
        ax.plot(epochs, loss, color="#1f77b4", alpha=0.35, lw=1, label="last minibatch of each epoch")
        ax.plot(epochs, smooth, color="#1f77b4", lw=2, label=f"moving average ({window})")
        ax.legend(frameon=False)
    else:
        ax.plot(epochs, loss, color="#1f77b4", lw=2)
        ax.annotate(f"{loss[-1]:.4f}", (epochs[-1], loss[-1]), textcoords="offset points", xytext=(-10, 8),
                    ha="right", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$L_{simple}$ (MSE on $\epsilon$)" + ("" if noisy else ", epoch mean"))
    ax.set_xlim(epochs[0], epochs[-1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print("Saved", out_path)


if __name__ == "__main__":
    main(*sys.argv[1:3])
