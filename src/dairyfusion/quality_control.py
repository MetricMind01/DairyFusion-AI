from __future__ import annotations

from collections import Counter
from typing import Any


# The cup is the object being inspected, not an inspection defect category.
NORMAL_CLASSES = {"cup"}


def build_quality_decision(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Create an advisory inspection result from YOLO predictions.

    This function does not decide whether food is safe or approve product
    release. Any detected target class is sent for human quality review.
    """
    target_detections = []

    for detection in detections:
        class_name = str(detection.get("class_name", "unknown")).strip().lower()
        if class_name not in NORMAL_CLASSES:
            target_detections.append(detection)

    class_counts = Counter(
        str(item.get("class_name", "unknown")).strip().lower()
        for item in target_detections
    )

    if target_detections:
        status = "REVIEW_REQUIRED"
        label = "Manual quality review required"
        message = (
            "The model detected one or more inspection target classes. "
            "Keep the product for review by a trained quality inspector."
        )
    else:
        status = "NO_TARGET_CLASS_DETECTED"
        label = "No target class detected"
        message = (
            "The model did not detect a non-cup target class above the selected "
            "confidence threshold. This does not prove that the product is "
            "defect-free or safe for release."
        )

    return {
        "status": status,
        "label": label,
        "requires_human_review": True,
        "target_detection_count": len(target_detections),
        "class_counts": dict(sorted(class_counts.items())),
        "message": message,
        "policy": "visual_screening_advisory_v1",
    }
