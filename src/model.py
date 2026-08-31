"""ResNet-18 classifier for 35-way corruption × severity prediction.

The forward pass is a stock torchvision ResNet-18 with a replaced linear head.
That keeps ONNX export straightforward (Conv, BN, ReLU, MaxPool, Add, GEMM).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.labels import NUM_CLASSES
from src.utils import IMAGENET_MEAN, IMAGENET_STD

# Expected inference tensor after ToTensor + Resize + ImageNet normalize.
DEFAULT_IMAGE_SIZE = 224
INPUT_LAYOUT = "NCHW"
INPUT_SHAPE = (1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)


def create_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build ResNet-18 with a ``num_classes``-way linear classifier.

    ImageNet initialization is used when ``pretrained=True`` because early
    ResNet filters already respond to edges, texture, and frequency patterns
    that distinguish noise, blur, and compression. The final layer is randomly
    initialized for the 35 corruption-severity classes.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.inference_mode()
def predict_one(
    model: nn.Module,
    image: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> tuple[int, float, torch.Tensor]:
    """Predict a single image.

    Parameters
    ----------
    image:
        Float tensor of shape ``(3, H, W)`` or ``(1, 3, H, W)``, already
        normalized with ImageNet mean/std. H and W should match the size used
        at training time (default 224).

    Returns
    -------
    class_id, confidence, probabilities
        ``confidence`` is the softmax probability of ``class_id``.
    """
    model.eval()
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError(f"Expected (1, 3, H, W) or (3, H, W); got {tuple(image.shape)}")
    if device is None:
        device = next(model.parameters()).device
    logits = model(image.to(device))
    probs = torch.softmax(logits, dim=1)[0]
    confidence, class_id = torch.max(probs, dim=0)
    return int(class_id.item()), float(confidence.item()), probs.cpu()


def describe_export_contract(image_size: int = DEFAULT_IMAGE_SIZE) -> dict[str, object]:
    return {
        "architecture": "torchvision.models.resnet18 with fc replaced",
        "input_layout": INPUT_LAYOUT,
        "input_shape": [1, 3, image_size, image_size],
        "input_dtype": "float32",
        "value_range_before_normalize": "[0, 1] after ToTensor",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "output": "logits of shape (1, 35)",
        "postprocess": "softmax → argmax for class id; max softmax as confidence",
    }
