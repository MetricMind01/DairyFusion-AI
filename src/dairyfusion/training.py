from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import DEFAULT_WEIGHTS, REPORTS_DIR, WEIGHTS_DIR


def _to_float(value: Any) -> float | None:
    """Convert a metric value to a regular Python float."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def evaluate_yolo(
    weights_path: str | Path = DEFAULT_WEIGHTS,
    data_path: str | Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate an existing YOLO checkpoint and save its metrics as JSON.

    The default split is the held-out test set. This function does not train
    or modify the supplied checkpoint.
    """
    from .config import DATASET_YAML

    weights_path = Path(weights_path)
    data_path = Path(data_path or DATASET_YAML)

    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data_path}")
    if split not in {"val", "test"}:
        raise ValueError("split must be either 'val' or 'test'")

    model = YOLO(str(weights_path))
    results = model.val(
        data=str(data_path),
        split=split,
        plots=True,
        verbose=False,
    )

    box_metrics = results.box
    precision = _to_float(box_metrics.mp)
    recall = _to_float(box_metrics.mr)
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)

    metrics: dict[str, Any] = {
        "model": weights_path.name,
        "split": split,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": _to_float(box_metrics.map50),
        "map50_95": _to_float(box_metrics.map),
        "per_class": [],
    }

    names = model.names
    class_precision = getattr(box_metrics, "p", [])
    class_recall = getattr(box_metrics, "r", [])
    class_ap50 = getattr(box_metrics, "ap50", [])
    class_ap = getattr(box_metrics, "ap", [])
    ap_class_index = getattr(box_metrics, "ap_class_index", None)
    if ap_class_index is None or len(ap_class_index) == 0:
        ap_class_index = list(range(len(class_ap50)))

    evaluated_ids: set[int] = set()
    for metric_idx, raw_class_id in enumerate(ap_class_index):
        class_id = int(raw_class_id)
        evaluated_ids.add(class_id)
        class_p = _to_float(class_precision[metric_idx]) if len(class_precision) > metric_idx else None
        class_r = _to_float(class_recall[metric_idx]) if len(class_recall) > metric_idx else None
        class_f1 = None
        if class_p is not None and class_r is not None and class_p + class_r:
            class_f1 = 2 * class_p * class_r / (class_p + class_r)

        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        ap_values = class_ap[metric_idx] if len(class_ap) > metric_idx else None
        class_map = _to_float(ap_values.mean()) if hasattr(ap_values, "mean") else _to_float(ap_values)

        metrics["per_class"].append({
            "class_id": class_id,
            "class_name": str(class_name),
            "precision": class_p,
            "recall": class_r,
            "f1": class_f1,
            "map50": _to_float(class_ap50[metric_idx]) if len(class_ap50) > metric_idx else None,
            "map50_95": class_map,
        })

    all_names = (
        {int(k): str(v) for k, v in names.items()}
        if isinstance(names, dict)
        else {idx: str(name) for idx, name in enumerate(names)}
    )
    missing_classes = [name for cid, name in sorted(all_names.items()) if cid not in evaluated_ids]
    if missing_classes:
        metrics["classes_without_instances"] = missing_classes

    save_dir = Path(results.save_dir)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    confusion_matrix = save_dir / "confusion_matrix.png"
    if confusion_matrix.is_file():
        target_cm = REPORTS_DIR / "confusion_matrix.png"
        shutil.copy2(confusion_matrix, target_cm)
        metrics["confusion_matrix"] = "reports/confusion_matrix.png"

    report_path = REPORTS_DIR / "model_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metrics["report_path"] = str(report_path)

    return metrics


def train_yolo(
    data_path: str | Path,
    model_name: str = "yolo11n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 8,
    workers: int = 2,
    device: str = "auto",
    patience: int = 20,
) -> Any:
    """Train YOLO using the settings exposed by scripts/train_model.py."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data_path}")

    model = YOLO(model_name)
    train_args: dict[str, Any] = {
        "data": str(data_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "patience": patience,
    }
    if device != "auto":
        train_args["device"] = device

    results = model.train(**train_args)
    best_checkpoint = Path(results.save_dir) / "weights" / "best.pt"
    if best_checkpoint.is_file():
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_checkpoint, DEFAULT_WEIGHTS)

    return results
