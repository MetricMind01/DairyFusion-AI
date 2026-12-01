from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_yolo_model(weights_path: str | Path):
    weights_path = Path(weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLO weights not found: {weights_path}"
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return YOLO(str(weights_path))


def predict_image(
    model: Any,
    image: Image.Image | np.ndarray,
    confidence: float = 0.25,
    iou: float = 0.45
) -> dict[str, Any]:

    if isinstance(image, Image.Image):
        source_rgb = np.asarray(image.convert("RGB"))
    else:
        source_rgb = np.asarray(image)

        if source_rgb.ndim != 3 or source_rgb.shape[2] not in (3, 4):
            raise ValueError("Expected an RGB/RGBA image array.")

        source_rgb = source_rgb[:, :, :3]

    source_bgr = source_rgb[:, :, ::-1].copy()

    result = model.predict(
        source=source_bgr,
        conf=confidence,
        iou=iou,
        verbose=False
    )[0]

    names = result.names
    detections = []

    if result.boxes is not None:
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)

        for box, score, class_id in zip(xyxy, confs, classes):
            if isinstance(names, dict):
                class_name = names.get(int(class_id), str(class_id))
            else:
                class_name = names[int(class_id)]

            detections.append({
                "class_id": int(class_id),
                "class_name": str(class_name),
                "confidence": float(score),
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3])
            })

    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1].copy()

    return {
        "detections": detections,
        "annotated_image": annotated_rgb,
        "image_shape": list(source_rgb.shape[:2])
    }
