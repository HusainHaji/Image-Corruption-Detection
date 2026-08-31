"""On-the-fly corrupted CIFAR-10 dataset (no corrupted images written to disk)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from src.corruptions import apply_corruption
from src.labels import NUM_CLASSES, class_id_to_type_severity, type_severity_to_class_id
from src.utils import IMAGENET_MEAN, IMAGENET_STD


def _balanced_class_ids(n_samples: int, seed: int) -> np.ndarray:
    """Assign class ids as evenly as possible, then shuffle with a fixed seed."""
    ids = np.arange(n_samples, dtype=np.int64) % NUM_CLASSES
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    return ids


def build_eval_transform(image_size: int) -> Callable[[torch.Tensor], torch.Tensor]:
    ops: list[Callable[[torch.Tensor], torch.Tensor]] = []
    if image_size != 32:
        ops.append(transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True))
    ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


class CorruptedCIFAR10(Dataset):
    """CIFAR-10 images with a single synthetic corruption and severity label.

    The original 10-way object label is discarded. The learning target is the
    35-way (corruption type × severity) class.

    Train vs test leakage: pass ``cifar_train=True`` only for images from the
    official CIFAR-10 training split, and ``cifar_train=False`` for the official
    test split. Validation should be a subset of training indices, never test
    images.

    Parameters
    ----------
    randomize_corruption:
        If True (training), each access samples a class from a per-(epoch, index)
        RNG so the same clean image can appear under different corruptions.
        If False (val/test), each index has a fixed, balanced class id.
    """

    def __init__(
        self,
        root: str,
        cifar_train: bool,
        *,
        indices: np.ndarray | list[int] | None = None,
        randomize_corruption: bool = False,
        seed: int = 42,
        image_size: int = 224,
        download: bool = True,
    ) -> None:
        super().__init__()
        self.base = datasets.CIFAR10(root=root, train=cifar_train, download=download)
        if indices is None:
            self.indices = np.arange(len(self.base), dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)
        self.randomize_corruption = randomize_corruption
        self.seed = int(seed)
        self.image_size = int(image_size)
        self._epoch = 0
        self._fixed_class_ids = _balanced_class_ids(len(self.indices), seed=self.seed + int(cifar_train))
        self.to_tensor = transforms.ToTensor()
        self.post_transform = build_eval_transform(self.image_size)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _rng_for_item(self, item_idx: int, class_id: int) -> np.random.Generator:
        # Mix epoch only when randomizing so val/test stay identical across runs.
        epoch_term = self._epoch if self.randomize_corruption else 0
        seed = (
            self.seed
            + 1_000_003 * epoch_term
            + 97 * int(item_idx)
            + 13 * int(class_id)
        ) % (2**32)
        return np.random.default_rng(seed)

    def __getitem__(self, item_idx: int) -> tuple[torch.Tensor, int]:
        cifar_idx = int(self.indices[item_idx])
        pil_image, _cifar_label = self.base[cifar_idx]
        image = self.to_tensor(pil_image)  # 3×32×32 in [0, 1]

        if self.randomize_corruption:
            rng_class = np.random.default_rng(
                (self.seed + 1_000_003 * self._epoch + 97 * item_idx) % (2**32)
            )
            class_id = int(rng_class.integers(0, NUM_CLASSES))
        else:
            class_id = int(self._fixed_class_ids[item_idx])

        corruption_idx, severity = class_id_to_type_severity(class_id)
        rng = self._rng_for_item(item_idx, class_id)
        corrupted = apply_corruption(image, corruption_idx, severity, rng=rng)
        tensor = self.post_transform(corrupted)
        return tensor, class_id


def make_train_val_indices(
    n_train: int, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a fraction of official CIFAR-10 *training* indices for validation."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_train)
    n_val = max(1, int(round(n_train * val_fraction)))
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    return train_idx, val_idx


def make_dataloaders(
    *,
    data_dir: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    image_size: int,
    val_fraction: float,
    download: bool = True,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    probe = datasets.CIFAR10(root=data_dir, train=True, download=download)
    n_train = len(probe)
    del probe
    train_indices, val_indices = make_train_val_indices(n_train, val_fraction, seed)

    train_set = CorruptedCIFAR10(
        data_dir,
        cifar_train=True,
        indices=train_indices,
        randomize_corruption=True,
        seed=seed,
        image_size=image_size,
        download=download,
    )
    val_set = CorruptedCIFAR10(
        data_dir,
        cifar_train=True,
        indices=val_indices,
        randomize_corruption=False,
        seed=seed + 1,
        image_size=image_size,
        download=False,
    )
    test_set = CorruptedCIFAR10(
        data_dir,
        cifar_train=False,
        indices=None,
        randomize_corruption=False,
        seed=seed + 2,
        image_size=image_size,
        download=download,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        persistent_workers=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    return train_loader, val_loader, test_loader


# Re-export for callers that build labels from a dataset sample
__all__ = [
    "CorruptedCIFAR10",
    "build_eval_transform",
    "make_dataloaders",
    "make_train_val_indices",
    "type_severity_to_class_id",
]
