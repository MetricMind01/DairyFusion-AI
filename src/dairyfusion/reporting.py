from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_inspection_report(
    filename: str,
    detections: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
    summary: str,
    summary_source: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    return {
        "project": "DairyFusion AI",
        "inspection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_filename": filename,
        "confidence_threshold": float(confidence_threshold),
        "prediction_count": len(detections),
        "predictions": detections,
        "retrieved_reference_context": [
            {
                "name": item.get("name"),
                "category": item.get("category"),
                "description": item.get("description"),
                "retrieval_score": item.get("retrieval_score"),
            }
            for item in retrieved
        ],
        "summary": summary,
        "summary_source": summary_source,
        "disclaimer": (
            "AI-assisted visual screening only. Predictions and generated summaries "
            "require human verification; they are not a food-safety or product-release decision."
        ),
    }


def report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# DairyFusion AI — Inspection Summary",
        "",
        f"**Image:** {report['image_filename']}",
        f"**Inspection time (UTC):** {report['inspection_timestamp_utc']}",
        f"**Confidence threshold:** {report['confidence_threshold']:.0%}",
        f"**Predictions:** {report['prediction_count']}",
        "",
        "## Model predictions",
    ]

    if report.get("predictions"):
        for item in report["predictions"]:
            lines.append(
                f"- {item['class_name']} — {item['confidence']:.1%} confidence; "
                f"box=({item['x1']:.1f}, {item['y1']:.1f}, "
                f"{item['x2']:.1f}, {item['y2']:.1f})"
            )
    else:
        lines.append("No predictions above the selected confidence threshold.")

    quality_control = report.get("quality_control")
    if isinstance(quality_control, dict):
        lines.extend(
            [
                "",
                "## Quality-control screening",
                f"**Status:** {quality_control.get('label', 'Not assessed')}",
                f"**Target detections:** {quality_control.get('target_detection_count', 0)}",
                str(quality_control.get("message", "")),
            ]
        )
        class_counts = quality_control.get("class_counts", {})
        if class_counts:
            lines.append("**Detected target classes:**")
            for class_name, count in class_counts.items():
                lines.append(f"- {class_name}: {count}")

    lines.extend(["", "## Retrieved reference context"])
    if report.get("retrieved_reference_context"):
        for item in report["retrieved_reference_context"]:
            lines.append(
                f"- **{item.get('name')}** ({item.get('category')}): "
                f"{item.get('description')}"
            )
    else:
        lines.append("No reference records retrieved.")

    lines.extend(
        [
            "",
            "## Inspection summary",
            str(report.get("summary", "")),
            "",
            "## Important limitation",
            str(report.get("disclaimer", "")),
            "",
        ]
    )
    return "\n".join(lines)
