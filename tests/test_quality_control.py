from dairyfusion.quality_control import build_quality_decision


def test_cup_detection_is_not_counted_as_inspection_target():
    result = build_quality_decision(
        [{"class_name": "cup", "confidence": 0.98}]
    )

    assert result["status"] == "NO_TARGET_CLASS_DETECTED"
    assert result["target_detection_count"] == 0
    assert result["requires_human_review"] is True


def test_detected_target_class_requires_review():
    result = build_quality_decision(
        [
            {"class_name": "cup", "confidence": 0.98},
            {"class_name": "plasticparticle", "confidence": 0.91},
            {"class_name": "hair", "confidence": 0.84},
        ]
    )

    assert result["status"] == "REVIEW_REQUIRED"
    assert result["target_detection_count"] == 2
    assert result["class_counts"] == {"hair": 1, "plasticparticle": 1}
