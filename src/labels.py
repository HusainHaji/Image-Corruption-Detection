"""35-class label mapping: 7 corruption types × 5 severity levels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NUM_CORRUPTIONS = 7
NUM_SEVERITIES = 5
NUM_CLASSES = NUM_CORRUPTIONS * NUM_SEVERITIES  # 35

CORRUPTION_NAMES: list[str] = [
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
    "brightness",
    "contrast",
    "jpeg_compression",
    "salt_and_pepper",
]

CORRUPTION_DISPLAY_NAMES: dict[str, str] = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "motion_blur": "Motion blur",
    "brightness": "Brightness change",
    "contrast": "Contrast change",
    "jpeg_compression": "JPEG compression",
    "salt_and_pepper": "Salt-and-pepper noise",
}


def type_severity_to_class_id(corruption_idx: int, severity: int) -> int:
    """Map (corruption index 0–6, severity 1–5) → class id 0–34.

    class_id = corruption_idx * 5 + (severity - 1)
    """
    if not 0 <= corruption_idx < NUM_CORRUPTIONS:
        raise ValueError(f"corruption_idx must be in [0, {NUM_CORRUPTIONS})")
    if not 1 <= severity <= NUM_SEVERITIES:
        raise ValueError(f"severity must be in [1, {NUM_SEVERITIES}]")
    return corruption_idx * NUM_SEVERITIES + (severity - 1)


def class_id_to_type_severity(class_id: int) -> tuple[int, int]:
    """Inverse of type_severity_to_class_id."""
    if not 0 <= class_id < NUM_CLASSES:
        raise ValueError(f"class_id must be in [0, {NUM_CLASSES})")
    corruption_idx = class_id // NUM_SEVERITIES
    severity = (class_id % NUM_SEVERITIES) + 1
    return corruption_idx, severity


def class_id_to_name(class_id: int) -> str:
    corruption_idx, severity = class_id_to_type_severity(class_id)
    return f"{CORRUPTION_NAMES[corruption_idx]}_sev{severity}"


def build_class_mapping() -> dict[str, Any]:
    classes = []
    for class_id in range(NUM_CLASSES):
        corruption_idx, severity = class_id_to_type_severity(class_id)
        name = CORRUPTION_NAMES[corruption_idx]
        classes.append(
            {
                "class_id": class_id,
                "corruption_index": corruption_idx,
                "corruption_name": name,
                "corruption_display_name": CORRUPTION_DISPLAY_NAMES[name],
                "severity": severity,
                "label": class_id_to_name(class_id),
            }
        )
    return {
        "formula": "class_id = corruption_index * 5 + (severity - 1)",
        "num_classes": NUM_CLASSES,
        "num_corruptions": NUM_CORRUPTIONS,
        "num_severities": NUM_SEVERITIES,
        "corruption_names": CORRUPTION_NAMES,
        "classes": classes,
    }


def save_class_mapping(path: str | Path) -> dict[str, Any]:
    mapping = build_class_mapping()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping
