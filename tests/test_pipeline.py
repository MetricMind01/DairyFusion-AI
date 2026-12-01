from dairyfusion.data import validate_dataset
from dairyfusion.knowledge import DefectRetriever, query_from_detections
from dairyfusion.reporting import build_inspection_report, report_to_markdown


def test_query_from_detections_prioritizes_defects():
    query = query_from_detections([
        {"class_name": "cup", "confidence": 0.98},
        {"class_name": "plasticparticle", "confidence": 0.91},
    ])
    assert "plasticparticle" in query
    assert "plastic particle" in query
    assert "cup:" not in query


def test_tfidf_retriever_finds_all_defect_classes():
    retriever = DefectRetriever(prefer_chroma=False)
    for defect_name in [
        "dustparticle",
        "eyelash",
        "foam",
        "hair",
        "insect",
        "overfill",
        "plasticparticle",
        "residue",
        "underfill",
        "waterbubble",
        "waterlayer",
    ]:
        results = retriever.retrieve_for_detections(
            [{"class_name": "cup"}, {"class_name": defect_name}],
            top_k=5,
        )
        names = [item["name"] for item in results]
        assert defect_name in names


def test_reporting_markdown_contains_predictions_and_qc():
    report = build_inspection_report(
        filename="cup_01.jpg",
        detections=[
            {
                "class_name": "hair",
                "confidence": 0.92,
                "x1": 10.0,
                "y1": 20.0,
                "x2": 50.0,
                "y2": 60.0,
            }
        ],
        retrieved=[
            {
                "name": "hair",
                "category": "foreign_material",
                "description": "A strand visually resembling hair.",
                "retrieval_score": 0.85,
            }
        ],
        summary="Detected 1 prediction for hair.",
        summary_source="local template",
        confidence_threshold=0.25,
    )
    report["quality_control"] = {
        "status": "REVIEW_REQUIRED",
        "label": "Manual quality review required",
        "target_detection_count": 1,
        "message": "Keep for review.",
        "class_counts": {"hair": 1},
    }
    markdown = report_to_markdown(report)
    assert "cup_01.jpg" in markdown
    assert "hair — 92.0% confidence" in markdown
    assert "Manual quality review required" in markdown


def test_validate_dataset_passes_on_project_data():
    from dairyfusion.config import DATASET_YAML

    if DATASET_YAML.is_file():
        result = validate_dataset(DATASET_YAML)
        assert result["valid"] is True
        assert result["splits"]["train"]["images"] == 393
        assert result["splits"]["val"]["images"] == 69
        assert result["splits"]["test"]["images"] == 27
