from dairyfusion.history import (
    get_inspection_report,
    get_recent_inspections,
    save_inspection,
)


def sample_report():
    return {
        "inspection_timestamp_utc": "2026-11-30T12:00:00+00:00",
        "image_filename": "sample.jpg",
        "confidence_threshold": 0.25,
        "prediction_count": 1,
        "predictions": [{"class_name": "hair", "confidence": 0.9}],
        "quality_control": {
            "status": "REVIEW_REQUIRED",
            "label": "Manual quality review required",
            "target_detection_count": 1,
        },
        "summary": "A target class was detected.",
        "summary_source": "local template",
    }


def test_save_and_load_inspection(tmp_path):
    database_path = tmp_path / "history.sqlite3"
    report = sample_report()

    inspection_id = save_inspection(
        report,
        inspection_key="sample-key",
        db_path=database_path,
    )
    loaded_report = get_inspection_report(inspection_id, db_path=database_path)
    recent = get_recent_inspections(db_path=database_path)

    assert loaded_report["image_filename"] == "sample.jpg"
    assert recent[0]["id"] == inspection_id
    assert recent[0]["decision_status"] == "REVIEW_REQUIRED"


def test_same_inspection_key_does_not_create_duplicate(tmp_path):
    database_path = tmp_path / "history.sqlite3"
    report = sample_report()

    first_id = save_inspection(report, "same-key", database_path)
    second_id = save_inspection(report, "same-key", database_path)

    assert first_id == second_id
    assert len(get_recent_inspections(db_path=database_path)) == 1
