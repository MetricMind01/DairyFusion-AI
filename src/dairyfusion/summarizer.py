from __future__ import annotations

import os
from typing import Any


def _fallback_summary(
    detections: list[dict[str, Any]],
    retrieved: list[dict[str, Any]]
) -> str:

    if not detections:
        return (
            "No objects were returned above the selected confidence threshold. "
            "This does not prove the cup is defect-free. "
            "Lighting, occlusion and model limitations may affect the result. "
            "Follow the site's normal visual quality-control procedure."
        )

    counts: dict[str, list[float]] = {}

    for detection in detections:
        name = str(detection.get("class_name", "unknown"))
        counts.setdefault(name, []).append(
            float(detection.get("confidence", 0.0))
        )

    parts = []

    for name, confidences in counts.items():
        parts.append(
            f"{len(confidences)} prediction(s) for '{name}' "
            f"(confidence range {min(confidences):.0%}–"
            f"{max(confidences):.0%})"
        )

    lines = [
        "The detector returned " + "; ".join(parts) + "."
    ]

    by_name = {
        item.get("name"): item
        for item in retrieved
    }

    for name in counts:
        if name in by_name:
            doc = by_name[name]
            lines.append(
                f"{name}: {doc.get('description', '')} "
                f"Inspection note: {doc.get('inspection_guidance', '')}"
            )

    lines.append(
        "These are model predictions and reference descriptions, "
        "not a confirmed food-safety assessment. "
        "A trained quality inspector should verify the image."
    )

    return "\n\n".join(lines)


def generate_defect_summary(
    detections: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
    use_openai: bool = True
) -> tuple[str, str]:

    api_key = os.getenv("OPENAI_API_KEY")

    if use_openai and api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

            response = client.chat.completions.create(
                model=model,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Write concise manufacturing inspection summaries. "
                            "Use only supplied predictions and reference text. "
                            "Do not invent defects, causes or food-safety conclusions. "
                            "Call detections model predictions, not confirmed facts. "
                            "Always state that human verification is required."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Predictions: {detections}\n"
                            f"Retrieved references: {retrieved}\n"
                            "Write a short inspection summary."
                        )
                    }
                ]
            )

            content = response.choices[0].message.content or ""

            if content.strip():
                return content.strip(), f"OpenAI ({model})"

        except Exception as exc:
            return (
                _fallback_summary(detections, retrieved),
                f"Template fallback (OpenAI unavailable: {type(exc).__name__})"
            )

    return (
        _fallback_summary(detections, retrieved),
        "Grounded local template (no API key configured)"
    )
