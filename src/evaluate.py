"""Evaluate a trained checkpoint: metrics, confusion matrix, error analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.dataset import make_dataloaders
from src.labels import (
    CORRUPTION_NAMES,
    NUM_CLASSES,
    NUM_SEVERITIES,
    class_id_to_name,
    class_id_to_type_severity,
    save_class_mapping,
)
from src.model import create_model
from src.utils import load_checkpoint, resolve_device, save_json, set_seed
from src.visualize import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--image-size", type=int, default=None, help="Override; default is the value stored in the checkpoint.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split", type=str, default="test", choices=("test", "val"))
    parser.add_argument("--top-confusions", type=int, default=20)
    return parser.parse_args()


@torch.inference_mode()
def collect_predictions(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, targets in tqdm(loader, desc="evaluate", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(targets.numpy().tolist())
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def most_common_confusions(
    cm: np.ndarray, k: int
) -> list[dict[str, object]]:
    pairs: list[tuple[int, int, int]] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append((count, i, j))
    pairs.sort(reverse=True)
    rows = []
    for count, true_id, pred_id in pairs[:k]:
        rows.append(
            {
                "count": count,
                "true_class_id": true_id,
                "pred_class_id": pred_id,
                "true_label": class_id_to_name(true_id),
                "pred_label": class_id_to_name(pred_id),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    save_class_mapping(results_dir / "class_mapping.json")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = load_checkpoint(ckpt_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    image_size = args.image_size or int(ckpt_args.get("image_size", 224))
    seed = int(ckpt_args.get("seed", args.seed))
    val_fraction = float(ckpt_args.get("val_fraction", args.val_fraction))

    _, val_loader, test_loader = make_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=seed,
        image_size=image_size,
        val_fraction=val_fraction,
    )
    loader = test_loader if args.split == "test" else val_loader

    model = create_model(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    y_true, y_pred = collect_predictions(model, loader, device)
    labels = list(range(NUM_CLASSES))
    target_names = [class_id_to_name(i) for i in labels]

    overall_acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    true_types = np.array([class_id_to_type_severity(int(c))[0] for c in y_true])
    pred_types = np.array([class_id_to_type_severity(int(c))[0] for c in y_pred])
    true_sevs = np.array([class_id_to_type_severity(int(c))[1] for c in y_true])
    pred_sevs = np.array([class_id_to_type_severity(int(c))[1] for c in y_pred])

    per_corr = {}
    for idx, name in enumerate(CORRUPTION_NAMES):
        mask = true_types == idx
        per_corr[name] = float(accuracy_score(y_true[mask], y_pred[mask])) if mask.any() else float("nan")

    per_sev = {}
    for sev in range(1, NUM_SEVERITIES + 1):
        mask = true_sevs == sev
        per_sev[str(sev)] = float(accuracy_score(y_true[mask], y_pred[mask])) if mask.any() else float("nan")

    # Type-only / severity-only (ignore the other factor) for extra insight.
    type_acc = float((true_types == pred_types).mean())
    severity_acc = float((true_sevs == pred_sevs).mean())

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_text = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names, digits=4, zero_division=0
    )
    confusions = most_common_confusions(cm, args.top_confusions)

    metrics = {
        "split": args.split,
        "n_samples": int(len(y_true)),
        "overall_accuracy": overall_acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "corruption_type_accuracy_ignore_severity": type_acc,
        "severity_accuracy_ignore_type": severity_acc,
        "per_corruption_accuracy": per_corr,
        "per_severity_accuracy": per_sev,
        "checkpoint": ckpt_path.as_posix(),
        "best_val_acc_at_save": checkpoint.get("val_acc"),
        "best_epoch": checkpoint.get("epoch"),
        "image_size": image_size,
        "device": str(device),
        "most_common_misclassifications": confusions,
    }
    save_json(results_dir / "metrics.json", metrics)
    (results_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    np.save(results_dir / "confusion_matrix.npy", cm)

    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, target_names, cm_path)

    rows = []
    for i in range(NUM_CLASSES):
        rows.append(
            {
                "class_id": i,
                "label": class_id_to_name(i),
                "support": int((y_true == i).sum()),
                "correct": int(((y_true == i) & (y_pred == i)).sum()),
            }
        )
    pd.DataFrame(rows).to_csv(results_dir / "per_class_counts.csv", index=False)

    print(f"Split: {args.split}  n={len(y_true)}")
    print(f"Overall accuracy: {overall_acc:.4f}")
    print(f"Precision / recall / F1 (macro): {precision_macro:.4f} / {recall_macro:.4f} / {f1_macro:.4f}")
    print(f"Corruption-type accuracy (ignore severity): {type_acc:.4f}")
    print(f"Severity accuracy (ignore type): {severity_acc:.4f}")
    print("Per-corruption accuracy:")
    for name, acc in per_corr.items():
        print(f"  {name:20s} {acc:.4f}")
    print("Per-severity accuracy:")
    for sev, acc in per_sev.items():
        print(f"  severity {sev}: {acc:.4f}")
    print(f"\nConfusion matrix PNG: {cm_path}")
    print(f"Classification report: {results_dir / 'classification_report.txt'}")
    print("Most common misclassifications:")
    for row in confusions[:10]:
        print(
            f"  {row['count']:5d}  {row['true_label']} → {row['pred_label']}"
        )


if __name__ == "__main__":
    main()
