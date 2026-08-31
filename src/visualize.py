"""Figures for a GitHub README: examples, severity grids, curves, confusion matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.corruptions import apply_corruption
from src.labels import CORRUPTION_DISPLAY_NAMES, CORRUPTION_NAMES, NUM_SEVERITIES

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
    }
)


def _to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return array


def plot_clean_examples(
    data_dir: str, out_path: Path, n: int = 8, seed: int = 0, download: bool = True
) -> None:
    dataset = datasets.CIFAR10(root=data_dir, train=False, download=download, transform=transforms.ToTensor())
    rng = np.random.RandomState(seed)
    idxs = rng.choice(len(dataset), size=n, replace=False)
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 2.1))
    for ax, idx in zip(axes, idxs):
        image, label = dataset[int(idx)]
        ax.imshow(_to_numpy_image(image))
        ax.set_title(dataset.classes[label], fontsize=8)
        ax.axis("off")
    fig.suptitle("Clean CIFAR-10 examples (official test split)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_corruption_overview(
    data_dir: str, out_path: Path, image_index: int = 12, severity: int = 3, download: bool = True
) -> None:
    dataset = datasets.CIFAR10(root=data_dir, train=False, download=download, transform=transforms.ToTensor())
    clean, _ = dataset[image_index]
    n = 1 + len(CORRUPTION_NAMES)
    fig, axes = plt.subplots(1, n, figsize=(1.7 * n, 2.4))
    axes[0].imshow(_to_numpy_image(clean))
    axes[0].set_title("Clean", fontsize=8)
    axes[0].axis("off")
    for i, name in enumerate(CORRUPTION_NAMES):
        rng = np.random.default_rng(1000 + i)
        corrupted = apply_corruption(clean, i, severity, rng=rng)
        axes[i + 1].imshow(_to_numpy_image(corrupted))
        axes[i + 1].set_title(CORRUPTION_DISPLAY_NAMES[name], fontsize=7)
        axes[i + 1].axis("off")
    fig.suptitle(f"Same image, each corruption at severity {severity}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_severity_grid(
    data_dir: str, out_path: Path, image_index: int = 12, download: bool = True
) -> None:
    dataset = datasets.CIFAR10(root=data_dir, train=False, download=download, transform=transforms.ToTensor())
    clean, _ = dataset[image_index]
    n_rows = len(CORRUPTION_NAMES)
    n_cols = 1 + NUM_SEVERITIES
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.45 * n_cols, 1.45 * n_rows))
    for r, name in enumerate(CORRUPTION_NAMES):
        axes[r, 0].imshow(_to_numpy_image(clean))
        axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title("Clean", fontsize=8)
        axes[r, 0].set_ylabel(CORRUPTION_DISPLAY_NAMES[name], fontsize=7, rotation=0, ha="right", va="center")
        for s in range(1, NUM_SEVERITIES + 1):
            rng = np.random.default_rng(2000 + 10 * r + s)
            corrupted = apply_corruption(clean, r, s, rng=rng)
            axes[r, s].imshow(_to_numpy_image(corrupted))
            axes[r, s].axis("off")
            if r == 0:
                axes[r, s].set_title(f"Sev {s}", fontsize=8)
    fig.suptitle("Severity levels 1–5 for every corruption type", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, results_dir: str | Path) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train")
    ax.plot(epochs, history["val_loss"], marker="o", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training and validation loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "loss_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, history["train_acc"], marker="o", label="Train")
    ax.plot(epochs, history["val_acc"], marker="o", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training and validation accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], out_path: Path, dpi: int = 220
) -> None:
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("35-class confusion matrix (corruption type × severity)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--history", type=str, default="results/history.json")
    parser.add_argument("--skip-examples", action="store_true")
    parser.add_argument("--skip-curves", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_examples:
        plot_clean_examples(args.data_dir, results_dir / "examples_clean.png")
        plot_corruption_overview(args.data_dir, results_dir / "examples_corruptions.png")
        plot_severity_grid(args.data_dir, results_dir / "examples_severities.png")
        print(f"Wrote example grids under {results_dir}")

    history_path = Path(args.history)
    if not args.skip_curves and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        plot_training_curves(history, results_dir)
        print(f"Wrote training curves under {results_dir}")
    elif not args.skip_curves:
        print(f"No history file at {history_path}; skipping curves.")


if __name__ == "__main__":
    main()
