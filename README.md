# Image Corruption Detection and Severity Classification

College-level computer vision project: given a **CIFAR-10** image that has been synthetically corrupted, predict **which of 7 corruption types** is present **and** its **severity (1–5)**. That is a single **35-class** classification problem.

This repository is the **PyTorch training and evaluation** stage. The model is a stock torchvision **ResNet-18** with a replaced linear head so a later **ONNX → C++ → CUDA** inference stack can export a simple graph (conv, batch-norm, ReLU, pooling, add, GEMM).

Measured accuracy, latency, and plots are produced when you run the scripts. They are **not** hard-coded in this README.

## Project goal

Train a lightweight CNN that, for one input image, outputs one of 35 labels:

```
class_id = corruption_index * 5 + (severity - 1)
```

| `corruption_index` | Name | Display name |
| ---: | --- | --- |
| 0 | `gaussian_noise` | Gaussian noise |
| 1 | `gaussian_blur` | Gaussian blur |
| 2 | `motion_blur` | Motion blur |
| 3 | `brightness` | Brightness change |
| 4 | `contrast` | Contrast change |
| 5 | `jpeg_compression` | JPEG compression |
| 6 | `salt_and_pepper` | Salt-and-pepper noise |

Severity is an integer **1–5**. Example: Gaussian blur at severity 3 → `class_id = 1 * 5 + 2 = 7`. The full table is written to `results/class_mapping.json` when you train or evaluate.

The original CIFAR-10 object class (airplane, cat, …) is **not** a training target. It is only the clean source imagery.

## Dataset generation

- Source: official **CIFAR-10** via `torchvision.datasets.CIFAR10(download=True)`.
- **Train / validation** images come only from the official **training split** (50,000 images). 10% of those indices are held out for validation (`--val-fraction`, default `0.1`).
- **Test** images come only from the official **test split** (10,000 images).
- Corruptions are applied **in memory** in `__getitem__`. Corrupted pixels are **not** written to disk.
- **No train/test leakage of clean images:** a test CIFAR image never appears in training, even under a different corruption.

**Training labels.** Each time a training image is drawn, a class id in `0…34` is sampled from a per-(epoch, index) RNG. The same clean photo can therefore appear under many type/severity combinations across epochs.

**Validation and test labels.** Each index is assigned a **fixed**, approximately balanced class id (shuffled with a split-specific seed). Motion-blur angle, brightness sign, contrast direction, and salt-and-pepper pixel locations still vary, but they are **deterministic** given `(seed, index, class_id)`.

## Corruption and severity definitions

Functions live in `src/corruptions.py`. Inputs are RGB tensors in **[0, 1]** with shape `(3, 32, 32)`. Outputs are clamped to `[0, 1]`.

| Corruption | Parameter | Severity 1 | 2 | 3 | 4 | 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian noise | Additive Gaussian **σ** (on [0, 1] pixels) | 0.04 | 0.08 | 0.14 | 0.22 | 0.35 |
| Gaussian blur | Gaussian **σ**; kernel size `2*ceil(3σ)+1` | 0.4 | 0.8 | 1.4 | 2.2 | 3.5 |
| Motion blur | Odd kernel **length** (px); **angle** ~ Uniform(0°, 180°) from RNG | 3 | 5 | 7 | 9 | 13 |
| Brightness | Additive **Δ**; **sign** chosen by RNG (darken or brighten) | 0.12 | 0.24 | 0.38 | 0.55 | 0.75 |
| Contrast | Torch `adjust_contrast` **factor**; decrease *or* increase chosen by RNG | 0.78 / 1.25 | 0.58 / 1.55 | 0.40 / 2.00 | 0.24 / 2.60 | 0.10 / 3.40 |
| JPEG | Pillow encode/decode **quality** (lower = stronger) | 70 | 45 | 28 | 16 | 8 |
| Salt-and-pepper | Fraction of pixels set to 0 or 1 (≈ half salt, half pepper) | 0.02 | 0.05 | 0.10 | 0.18 | 0.32 |

These levels are meant to be **visually distinct** on 32×32 images. They are not claimed to match ImageNet-C or any other published benchmark.

## Model architecture

- **Backbone:** `torchvision.models.resnet18`
- **Head:** `nn.Linear(512, 35)` replacing `fc`
- **Default weights:** ImageNet-1K (`ResNet18_Weights.IMAGENET1K_V1`). Early filters already respond to edges, grain, and blur, which is useful for this task. The new 35-way layer is trained from scratch. Pass `--no-pretrained` to train the whole net randomly initialized.
- **Input (default):** `N×3×224×224` float32, **NCHW**. CIFAR 32×32 images are bilinearly resized after corruption.
- **Normalization (ImageNet):** mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.
- **Output:** logits `(N, 35)`. Class = `argmax`; confidence = max softmax.

Single-image helper: `src.model.predict_one`. The same contract is saved inside `checkpoints/best.pt` under `export_contract` for a later ONNX export.

The forward pass does not use custom autograd or non-standard ops.

## Training procedure

Implemented in `src/train.py`:

- Device: `--device auto` uses CUDA when `torch.cuda.is_available()`, otherwise CPU
- Optimizer: **AdamW**, weight decay `0.01`
- Learning rates: backbone `0.1 * --lr`, classifier `--lr` (default `3e-4`)
- Schedule: **cosine annealing** over `--epochs` (default **12**)
- Loss: cross-entropy
- AMP: CUDA GradScaler unless `--no-amp`
- Batch size default **64** (reduce if you run out of VRAM)
- Checkpoints: `checkpoints/last.pt` every epoch; `checkpoints/best.pt` when **validation accuracy** improves
- After training, the **best** checkpoint is scored on the held-out **test** split (overall accuracy only). Full metrics come from `src/evaluate.py`

Defaults are aimed at a student laptop with an NVIDIA RTX GPU. They do not assume a specific SKU.

## Evaluation methodology

`src/evaluate.py` (default split: official CIFAR-10 **test** images, corrupted with the fixed mapping described above):

- Overall accuracy
- Per-corruption accuracy (all severities of that type)
- Per-severity accuracy (all types at that severity)
- Macro and weighted precision, recall, F1
- Auxiliary: type accuracy ignoring severity, severity accuracy ignoring type
- 35×35 confusion matrix (PNG + `.npy`)
- sklearn classification report
- Ranked list of the most common off-diagonal confusions

There is no accuracy targeting, class reweighting to hit a number, or test-set reuse during model selection. Model selection uses **validation accuracy** only.

## How the pieces fit together

```
CIFAR-10 (official splits)
        │
        ▼
CorruptedCIFAR10   ── applies one of 7 corruptions at severity 1–5
        │
        ▼
Resize 32→224, ImageNet normalize
        │
        ▼
ResNet-18 (pretrained) + Linear(512, 35)
        │
        ├── train.py      → checkpoints/best.pt, results/history.json, loss/acc curves
        ├── evaluate.py   → metrics.json, confusion matrix, classification report
        └── visualize.py  → clean / corruption / severity example grids
```

| Path | Role |
| --- | --- |
| `src/corruptions.py` | Deterministic corruption operators and severity tables |
| `src/labels.py` | 35-class mapping and JSON export |
| `src/dataset.py` | On-the-fly dataset and train/val/test loaders |
| `src/model.py` | ResNet-18 factory, `predict_one`, ONNX-oriented input contract |
| `src/train.py` | Training loop, AMP, checkpointing |
| `src/evaluate.py` | Full test/val report |
| `src/visualize.py` | README-ready figures |
| `src/utils.py` | Seeds, device, checkpoint load |
| `data/` | CIFAR-10 download cache |
| `checkpoints/` | `best.pt`, `last.pt` |
| `results/` | Metrics, plots, `class_mapping.json` |
| `models/` | Reserved for a later ONNX artifact |

## How to run (fresh environment)

From the **repository root**. Python **3.11+**.

Install a PyTorch build that matches your GPU (see [pytorch.org](https://pytorch.org/get-started/locally/)). CPU-only also works, but training will be slow.

### Windows (PowerShell)

```powershell
cd path\to\Imagecorruption
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `pip install torch` gives you CPU wheels and you have NVIDIA CUDA, install the CUDA wheel from the official selector **before** or instead of the generic `torch` line, then `pip install -r requirements.txt`.

### Linux / macOS

```bash
cd path/to/Imagecorruption
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Commands

Generate example figures (downloads CIFAR-10 on first run):

```bash
python -m src.visualize --skip-curves
```

Train (GPU if available):

```bash
python -m src.train --epochs 12 --batch-size 64 --lr 3e-4 --num-workers 2 --seed 42 --device auto
```

If you hit out-of-memory:

```bash
python -m src.train --batch-size 32 --num-workers 0
```

CPU-only smoke check (not for a real accuracy number):

```bash
python -m src.train --epochs 1 --batch-size 16 --num-workers 0 --device cpu --no-pretrained --image-size 64
```

Evaluate the best checkpoint:

```bash
python -m src.evaluate --checkpoint checkpoints/best.pt --split test --device auto
```

Redraw training curves after `history.json` exists:

```bash
python -m src.visualize
```

### Useful flags

| Flag | Meaning |
| --- | --- |
| `--batch-size` | Mini-batch size |
| `--epochs` | Training epochs |
| `--lr` | Head learning rate (backbone uses `0.1 * lr`) |
| `--num-workers` | DataLoader workers (use `0` if Windows multiprocessing misbehaves) |
| `--seed` | Global seed |
| `--device` | `auto`, `cpu`, `cuda`, `cuda:0`, … |
| `--image-size` | Spatial size after corruption (default 224) |
| `--no-pretrained` | Random ResNet-18 init |
| `--no-amp` | Disable mixed precision |
| `--data-dir` | CIFAR download root (default `data`) |

## Expected outputs

After **visualize**:

- `results/examples_clean.png`
- `results/examples_corruptions.png`
- `results/examples_severities.png`

After **train**:

- `checkpoints/best.pt`, `checkpoints/last.pt`
- `results/class_mapping.json`
- `results/history.json`, `results/train_summary.json`
- `results/loss_curve.png`, `results/accuracy_curve.png`

After **evaluate**:

- `results/metrics.json` (overall / per-corruption / per-severity / P-R-F1 / top confusions)
- `results/classification_report.txt`
- `results/confusion_matrix.png` (high-resolution 35×35)
- `results/confusion_matrix.npy`
- `results/per_class_counts.csv`

Open `results/metrics.json` for the measured test accuracy. A rough **80–90%** overall accuracy is a project aspiration with pretrained ResNet-18 at 224²; report whatever you actually get.

## How to reproduce the experiment

Use the same CLI values. Defaults that define the run:

- `--seed 42`
- `--val-fraction 0.1`
- `--image-size 224`
- ImageNet pretrained weights **on**
- Corruption tables in `src/corruptions.py` (do not change them if you want the same task)
- Official CIFAR-10 train/test files from torchvision

CuDNN is set to deterministic mode by default (`--no-deterministic` to prefer speed). Bit-exact GPU reproducibility is still not guaranteed across drivers and PyTorch builds, but splits and synthetic labels will match.

## Single-image inference (Python)

```python
import torch
from src.model import create_model, predict_one
from src.labels import class_id_to_name
from src.utils import load_checkpoint

ckpt = load_checkpoint("checkpoints/best.pt", map_location="cpu")
model = create_model(pretrained=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# image: float tensor (3, 224, 224), already ImageNet-normalized
class_id, confidence, probs = predict_one(model, image)
print(class_id_to_name(class_id), confidence)
```

Expected tensor: **`1×3×224×224`**, ImageNet mean/std as above. That is the intended ONNX input.

## Future work (out of scope here)

PyTorch → ONNX export → C++ runtime → CUDA kernels / TensorRT → profiling → Docker → GitHub Actions. Keep the Python graph simple so that path stays boring in a good way.
