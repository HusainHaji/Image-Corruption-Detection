"""Train a 35-class ResNet-18 corruption/severity classifier."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow `python src/train.py` as well as `python -m src.train` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.dataset import make_dataloaders
from src.labels import NUM_CLASSES, save_class_mapping
from src.model import create_model, describe_export_contract
from src.utils import load_checkpoint, resolve_device, save_json, set_seed
from src.visualize import plot_training_curves
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | cuda:0 ...")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision.")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--no-deterministic", action="store_false", dest="deterministic")
    return parser.parse_args()


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    train: bool,
    epoch: int,
    desc: str,
) -> tuple[float, float]:
    if train:
        model.train()
        dataset = loader.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    use_amp = scaler is not None and device.type == "cuda"

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        progress = tqdm(loader, desc=desc, leave=False)
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    assert scaler is not None
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_seen += batch_size
            progress.set_postfix(
                loss=f"{total_loss / max(total_seen, 1):.4f}",
                acc=f"{total_correct / max(total_seen, 1):.3f}",
            )

    return total_loss / max(total_seen, 1), total_correct / max(total_seen, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)
    device = resolve_device(args.device)

    checkpoints_dir = Path(args.checkpoints_dir)
    results_dir = Path(args.results_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    mapping_path = results_dir / "class_mapping.json"
    save_class_mapping(mapping_path)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Pretrained ImageNet weights: {not args.no_pretrained}")
    print(f"Image size: {args.image_size}")
    print(f"Class mapping written to {mapping_path}")

    train_loader, val_loader, test_loader = make_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        image_size=args.image_size,
        val_fraction=args.val_fraction,
    )
    print(
        f"Samples  train={len(train_loader.dataset)}  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}"
    )

    model = create_model(num_classes=NUM_CLASSES, pretrained=not args.no_pretrained)
    model.to(device)

    # Smaller step size on the pretrained backbone; larger on the new head.
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = list(model.fc.parameters())
    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_seconds": [],
        "lr": [],
    }
    best_val_acc = -1.0
    best_path = checkpoints_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = run_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            train=True,
            epoch=epoch,
            desc=f"train {epoch}/{args.epochs}",
        )
        val_loss, val_acc = run_one_epoch(
            model,
            val_loader,
            optimizer=None,
            criterion=criterion,
            device=device,
            scaler=None,
            train=False,
            epoch=epoch,
            desc=f"val   {epoch}/{args.epochs}",
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0
        current_lr = optimizer.param_groups[1]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_seconds"].append(elapsed)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:02d}/{args.epochs}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  "
            f"lr={current_lr:.2e}  time={elapsed:.1f}s"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "val_loss": val_loss,
            "args": vars(args),
            "export_contract": describe_export_contract(args.image_size),
            "num_classes": NUM_CLASSES,
        }
        torch.save(checkpoint, checkpoints_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, best_path)
            print(f"  saved new best checkpoint ({best_val_acc:.4f}) → {best_path}")

    save_json(results_dir / "history.json", history)
    plot_training_curves(history, results_dir)

    # Report test accuracy of the best validation checkpoint (not last epoch).
    best_ckpt = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_acc = run_one_epoch(
        model,
        test_loader,
        optimizer=None,
        criterion=criterion,
        device=device,
        scaler=None,
        train=False,
        epoch=0,
        desc="test",
    )
    summary = {
        "best_val_acc": best_val_acc,
        "best_epoch": best_ckpt["epoch"],
        "test_loss": test_loss,
        "test_acc": test_acc,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "pretrained": not args.no_pretrained,
        "seed": args.seed,
    }
    save_json(results_dir / "train_summary.json", summary)
    print(
        f"Done. best_val_acc={best_val_acc:.4f} (epoch {best_ckpt['epoch']})  "
        f"test_acc={test_acc:.4f}"
    )
    print("Run evaluation for the full report:")
    print(
        f"  python -m src.evaluate --checkpoint {best_path.as_posix()} "
        f"--data-dir {args.data_dir} --results-dir {args.results_dir}"
    )


if __name__ == "__main__":
    main()
