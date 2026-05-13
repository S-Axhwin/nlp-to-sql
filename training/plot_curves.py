"""
Plot Training Curves
====================
Generates training/validation loss curves from the training log.
Saves to training/outputs/training_curves.png

Run after training:
    python training/plot_curves.py
"""

import json
from pathlib import Path

LOG_FILE = "training/outputs/training_log.json"
OUTPUT_FILE = "training/outputs/training_curves.png"


def plot_curves():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    with open(LOG_FILE) as f:
        log = json.load(f)

    history = log["history"]
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    best_epoch = log.get("best_epoch", None)
    best_val_loss = log.get("best_val_loss", None)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_losses, "b-o", label="Train Loss", linewidth=2, markersize=5)
    ax.plot(epochs, val_losses, "r-o", label="Validation Loss", linewidth=2, markersize=5)

    if best_epoch:
        ax.axvline(x=best_epoch, color="green", linestyle="--", alpha=0.7,
                   label=f"Best Epoch {best_epoch} (val_loss={best_val_loss})")

    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Loss", fontsize=13)
    ax.set_title("T5-small Fine-tuning on Spider (Text-to-SQL)", fontsize=15)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_FILE, dpi=150)
    print(f"✅ Saved training curves to {OUTPUT_FILE}")


if __name__ == "__main__":
    plot_curves()
