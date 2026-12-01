from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from dairyfusion.config import ARTIFACTS_DIR, DEFAULT_WEIGHTS, REPORTS_DIR
from dairyfusion.history import (
    get_inspection_report,
    get_recent_inspections,
    save_inspection,
)
from dairyfusion.inference import load_yolo_model, predict_image
from dairyfusion.knowledge import DefectRetriever
from dairyfusion.quality_control import build_quality_decision
from dairyfusion.reporting import build_inspection_report, report_to_markdown
from dairyfusion.summarizer import generate_defect_summary


# ---------------------------------------------------------------------
# Page setup and visual styling
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="DairyFusion AI | Visual Inspection",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --df-ink: #17232d;
            --df-muted: #667784;
            --df-line: #e5ebee;
            --df-soft: #f5f8f8;
            --df-teal: #147d78;
            --df-teal-dark: #0e625e;
        }
        .stApp {
            background: #fbfcfc;
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: #f4f7f7;
            border-right: 1px solid var(--df-line);
        }
        .df-brand {
            font-size: 1.7rem;
            font-weight: 750;
            letter-spacing: -0.045em;
            color: var(--df-ink);
            margin-bottom: 0;
        }
        .df-subtitle {
            color: var(--df-muted);
            font-size: 0.91rem;
            margin-top: 0.2rem;
        }
        .df-eyebrow {
            color: var(--df-teal);
            text-transform: uppercase;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.12em;
            margin-bottom: 0.3rem;
        }
        .df-section {
            color: var(--df-ink);
            font-size: 1.13rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0.4rem 0 0.2rem 0;
        }
        .df-muted {
            color: var(--df-muted);
            font-size: 0.88rem;
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--df-line);
            border-radius: 12px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: var(--df-muted);
            font-size: 0.82rem;
        }
        [data-testid="stMetricValue"] {
            color: var(--df-ink);
            font-weight: 720;
        }
        div[data-testid="stFileUploader"] {
            background: white;
            border: 1px dashed #b8c9c9;
            border-radius: 14px;
            padding: 0.65rem;
        }
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 9px;
            font-weight: 650;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.2rem;
            border-bottom: 1px solid var(--df-line);
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.75rem 0.15rem;
            font-weight: 650;
        }
        .stTabs [aria-selected="true"] {
            color: var(--df-teal-dark);
        }
        hr {
            border-color: var(--df-line);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Cached resources and small helpers
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading YOLO11 model...")
def get_model(weights_path: str, modified_time: float):
    return load_yolo_model(weights_path)


@st.cache_resource(show_spinner="Preparing defect knowledge retrieval...")
def get_retriever():
    return DefectRetriever()


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def metric_value(metrics: dict, key: str):
    value = metrics.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percent(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def image_report_name(filename: str, suffix: str) -> str:
    stem = Path(filename).stem or "inspection"
    return f"{stem}_inspection.{suffix}"


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown('<p class="df-brand">DairyFusion AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="df-subtitle">Yoghurt cup defect detection</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    weights_path = Path(DEFAULT_WEIGHTS)
    st.markdown("**Model status**")
    if weights_path.is_file():
        st.success(f"YOLO11 weights ready · {weights_path.name}")
    else:
        st.error("Model weights not found")
        st.caption(f"Expected location: {weights_path}")

    with st.expander("Detection settings", expanded=False):
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Predictions below this confidence are not displayed.",
        )
        iou_threshold = st.slider(
            "NMS IoU threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            help="Controls overlap filtering during object detection.",
        )
        use_llm = st.checkbox(
            "Use OpenAI summary when API key is set",
            value=True,
            help="Falls back to the grounded local template if OPENAI_API_KEY is not configured.",
        )

    st.divider()
   


# ---------------------------------------------------------------------
# Header and navigation
# ---------------------------------------------------------------------

header_left, header_right = st.columns([0.74, 0.26], vertical_alignment="center")
with header_left:
    st.markdown('<p class="df-eyebrow">AI-assisted visual quality inspection</p>', unsafe_allow_html=True)
    st.markdown('<p class="df-brand">DairyFusion AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="df-subtitle">Detect, review and understand visible yoghurt-cup defects.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;color:#667784;font-size:.82rem;">'
        '<b style="color:#147d78;">YOLO11</b> &nbsp;·&nbsp; RAG &nbsp;·&nbsp; Streamlit'
        '</div>',
        unsafe_allow_html=True,
    )

st.write("")
detection_tab, analytics_tab, history_tab, project_tab = st.tabs(
    ["Image inspection", "Dataset & model", "Inspection history", "Project overview"]
)


# ---------------------------------------------------------------------
# Image inspection
# ---------------------------------------------------------------------

with detection_tab:
    st.markdown('<p class="df-section">Inspect product images</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="df-muted">Upload one or more images. Each image is processed independently.</p>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose yoghurt cup images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="dairyfusion_uploads",
    )

    if not weights_path.is_file():
        st.warning("Place your trained checkpoint at `weights/best.pt` to start inspection.")

    elif uploaded_files:
        try:
            model = get_model(str(weights_path.resolve()), weights_path.stat().st_mtime)
            retriever = get_retriever()
            all_reports = []
            progress = st.progress(0, text="Preparing inspection...")

            for index, uploaded in enumerate(uploaded_files, start=1):
                image_bytes = uploaded.getvalue()
                image_hash = hashlib.sha256(image_bytes).hexdigest()

                try:
                    original = Image.open(BytesIO(image_bytes)).convert("RGB")

                    with st.spinner(f"Analysing {uploaded.name}..."):
                        prediction = predict_image(
                            model,
                            original,
                            confidence=confidence,
                            iou=iou_threshold,
                        )
                        detections = prediction["detections"]
                        decision = build_quality_decision(detections)
                        retrieved = retriever.retrieve_for_detections(detections, top_k=5)
                        summary, summary_source = generate_defect_summary(
                            detections,
                            retrieved,
                            use_openai=use_llm,
                        )

                    report = build_inspection_report(
                        uploaded.name,
                        detections,
                        retrieved,
                        summary,
                        summary_source,
                        confidence,
                    )
                    report["quality_control"] = decision
                    report["iou_threshold"] = float(iou_threshold)
                    report["model_weights"] = weights_path.name
                    model_modified = weights_path.stat().st_mtime_ns
                    key_text = (
                        f"{image_hash}|{weights_path.resolve()}|{model_modified}|"
                        f"{confidence:.2f}|{iou_threshold:.2f}"
                    )
                    inspection_key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
                    save_inspection(report, inspection_key=inspection_key)
                    all_reports.append(report)

                    with st.container(border=True):
                        title_col, target_col, count_col = st.columns(
                            [0.60, 0.20, 0.20], vertical_alignment="center"
                        )
                        with title_col:
                            st.markdown(f"**{index:02d} · {uploaded.name}**")
                        with target_col:
                            st.metric("Defect detections", decision["target_detection_count"])
                        with count_col:
                            st.metric("Total predictions", len(detections))

                        if decision["status"] == "REVIEW_REQUIRED":
                            st.warning(f"**{decision['label']}** — {decision['message']}")
                        else:
                            st.info(f"**{decision['label']}** — {decision['message']}")

                        original_col, result_col = st.columns(2, gap="large")
                        with original_col:
                            st.caption("Original image")
                            st.image(original, use_container_width=True)
                        with result_col:
                            st.caption("YOLO11 detection")
                            st.image(prediction["annotated_image"], use_container_width=True)

                        if detections:
                            st.markdown("**Detected objects**")
                            detection_table = pd.DataFrame(detections)
                            detection_table = detection_table.rename(
                                columns={
                                    "class_name": "Class",
                                    "confidence": "Confidence",
                                    "x1": "X1",
                                    "y1": "Y1",
                                    "x2": "X2",
                                    "y2": "Y2",
                                }
                            )
                            detection_table["Confidence"] = detection_table["Confidence"].map(
                                lambda value: f"{value:.1%}"
                            )
                            detection_table = detection_table[
                                ["Class", "Confidence", "X1", "Y1", "X2", "Y2"]
                            ]
                            st.dataframe(
                                detection_table,
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.info(
                                "No objects were detected above the selected confidence threshold. "
                                "This does not establish that the image is defect-free."
                            )

                        st.markdown("**Inspection summary**")
                        st.write(summary)
                        st.caption(
                            f"Knowledge retrieval: {retriever.backend} · Summary: {summary_source}"
                        )

                        with st.expander("Reference information used"):
                            if retrieved:
                                for reference in retrieved:
                                    st.markdown(f"**{reference.get('name', 'Reference')}**")
                                    st.write(reference.get("description", ""))
                                    guidance = reference.get("inspection_guidance")
                                    if guidance:
                                        st.caption(guidance)
                            else:
                                st.caption("No matching knowledge-base references were retrieved.")

                        download_col1, download_col2 = st.columns(2)
                        with download_col1:
                            st.download_button(
                                "Download JSON",
                                data=json.dumps(report, indent=2),
                                file_name=image_report_name(uploaded.name, "json"),
                                mime="application/json",
                                key=f"json_{index}_{image_hash[:10]}",
                                use_container_width=True,
                            )
                        with download_col2:
                            st.download_button(
                                "Download summary",
                                data=report_to_markdown(report),
                                file_name=image_report_name(uploaded.name, "md"),
                                mime="text/markdown",
                                key=f"md_{index}_{image_hash[:10]}",
                                use_container_width=True,
                            )

                except Exception as exc:
                    st.error(f"Could not process {uploaded.name}: {exc}")

                progress.progress(
                    index / len(uploaded_files),
                    text=f"Processed {index} of {len(uploaded_files)} images",
                )

            progress.empty()

            if all_reports:
                st.divider()
                st.markdown('<p class="df-section">Inspection export</p>', unsafe_allow_html=True)
                st.caption(f"{len(all_reports)} image report(s) are ready.")
                zip_buffer = BytesIO()
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                    for report in all_reports:
                        stem = Path(report["image_filename"]).stem
                        archive.writestr(
                            f"{stem}_inspection.json",
                            json.dumps(report, indent=2),
                        )
                        archive.writestr(
                            f"{stem}_inspection.md",
                            report_to_markdown(report),
                        )

                st.download_button(
                    "Download all reports (ZIP)",
                    data=zip_buffer.getvalue(),
                    file_name="dairyfusion_inspection_reports.zip",
                    mime="application/zip",
                    type="primary",
                )

        except Exception as exc:
            st.error(f"Inspection could not be started: {exc}")

    else:
        st.markdown(
            """
            <div style="background:#f5f8f8;border:1px solid #e5ebee;border-radius:14px;
                        padding:1.25rem 1.4rem;margin-top:.5rem;">
                <div style="font-weight:700;color:#17232d;margin-bottom:.25rem;">
                    Ready for image inspection
                </div>
                <div style="color:#667784;font-size:.9rem;">
                    Select product images above to view annotated detections and
                    evidence-based defect summaries.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Dataset and model analytics
# ---------------------------------------------------------------------

with analytics_tab:
    eda_directory = REPORTS_DIR / "eda"
    dataset_summary = read_json(eda_directory / "dataset_summary.json")
    model_metrics = read_json(REPORTS_DIR / "model_metrics.json")

    st.markdown('<p class="df-section">Dataset overview</p>', unsafe_allow_html=True)
    if dataset_summary:
        total_images = dataset_summary.get("total_images", 0)
        total_objects = dataset_summary.get("total_objects", 0)
        total_classes = dataset_summary.get("total_classes", 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Images", f"{total_images:,}")
        c2.metric("Annotated objects", f"{total_objects:,}")
        c3.metric("Classes", total_classes)

        split_data = dataset_summary.get("splits", {})
        split_cols = st.columns(max(1, len(split_data)))
        for column, (split_name, values) in zip(split_cols, split_data.items()):
            with column:
                st.metric(f"{split_name.title()} images", values.get("images", 0))
                st.caption(f"{values.get('objects', 0):,} annotated objects")

        st.markdown("**Dataset distribution**")
        distribution = dataset_summary.get("class_distribution", {})
        if distribution:
            distribution_frame = pd.DataFrame(
                {"Class": list(distribution.keys()), "Instances": list(distribution.values())}
            ).sort_values("Instances", ascending=False)
            st.bar_chart(distribution_frame.set_index("Class"), height=260)

        chart_layout = [
            ("Defect class distribution", "defect_class_distribution.png"),
            ("Bounding-box centre locations", "box_location_heatmap.png"),
            ("Bounding-box dimensions", "box_dimensions.png"),
        ]
        for start in range(0, len(chart_layout), 2):
            chart_cols = st.columns(2, gap="large")
            for column, (chart_title, chart_file) in zip(
                chart_cols, chart_layout[start:start + 2]
            ):
                chart_path = eda_directory / chart_file
                with column:
                    st.markdown(f"**{chart_title}**")
                    if chart_path.is_file():
                        st.image(str(chart_path), use_container_width=True)
                    else:
                        st.caption("Chart not generated yet.")

        missing_test = dataset_summary.get("classes_without_test_instances", [])
        if missing_test:
            st.warning(
                "No labelled test examples for: " + ", ".join(missing_test)
                + ". Model performance cannot be assessed for these classes on this test split."
            )
    else:
        st.info("Dataset analysis is not available yet. Run `python scripts/run_eda.py`.")

    st.divider()
    st.markdown('<p class="df-section">Model performance</p>', unsafe_allow_html=True)

    if model_metrics:
        if model_metrics.get("split"):
            st.caption(
                f"Evaluation split: **{str(model_metrics['split']).upper()}**"
                f" · Checkpoint: **{model_metrics.get('model', 'best.pt')}**"
            )

        p, r, f1, map50, map5095 = st.columns(5)
        p.metric("Precision", percent(metric_value(model_metrics, "precision")))
        r.metric("Recall", percent(metric_value(model_metrics, "recall")))
        f1.metric("F1-score", percent(metric_value(model_metrics, "f1")))
        map50.metric("mAP @ 0.5", percent(metric_value(model_metrics, "map50")))
        map5095.metric("mAP @ 0.5:0.95", percent(metric_value(model_metrics, "map50_95")))

        per_class = model_metrics.get("per_class", [])
        if per_class:
            st.markdown("**Per-class performance**")
            class_frame = pd.DataFrame(per_class)
            display_columns = [
                column for column in
                ["class_name", "precision", "recall", "f1", "map50", "map50_95"]
                if column in class_frame.columns
            ]
            display_frame = class_frame[display_columns].copy()
            display_frame = display_frame.rename(
                columns={
                    "class_name": "Class",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1-score",
                    "map50": "mAP@0.5",
                    "map50_95": "mAP@0.5:0.95",
                }
            )
            for column in display_frame.columns[1:]:
                display_frame[column] = display_frame[column].map(
                    lambda value: "—" if pd.isna(value) else f"{value:.1%}"
                )
            st.dataframe(display_frame, use_container_width=True, hide_index=True)

            import matplotlib.pyplot as plt

            st.markdown("**Per-class detection metrics chart**")
            fig, ax = plt.subplots(figsize=(10, 4))
            x = range(len(class_frame))
            width = 0.25
            ax.bar(
                [i - width for i in x],
                class_frame["precision"].fillna(0) * 100,
                width=width,
                label="Precision (%)",
                color="#147d78",
            )
            ax.bar(
                list(x),
                class_frame["recall"].fillna(0) * 100,
                width=width,
                label="Recall (%)",
                color="#4ba3a0",
            )
            ax.bar(
                [i + width for i in x],
                class_frame["map50_95"].fillna(0) * 100,
                width=width,
                label="mAP@0.5:0.95 (%)",
                color="#17232d",
            )
            ax.set_xticks(list(x))
            ax.set_xticklabels(class_frame["class_name"], rotation=35, ha="right")
            ax.set_ylim(0, 108)
            ax.set_ylabel("Score (%)")
            ax.set_title("Per-class Evaluation Performance")
            ax.legend(loc="lower right")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        confusion_path = model_metrics.get("confusion_matrix")
        if confusion_path:
            confusion_file = Path(confusion_path)
            if not confusion_file.is_absolute():
                confusion_file = ROOT / confusion_file
            if confusion_file.is_file():
                with st.expander("Confusion matrix"):
                    st.image(str(confusion_file), use_container_width=True)

        if model_metrics.get("split") == "test" and dataset_summary:
            missing = dataset_summary.get("classes_without_test_instances", [])
            if missing:
                st.caption(
                    "Interpretation note: the test split contains no labelled examples "
                    f"for {', '.join(missing)}. The aggregate scores do not demonstrate "
                    "performance on those classes."
                )
    else:
        st.info("Model metrics are not available yet. Run `python scripts/evaluate_model.py --split test`.")

    st.caption(
        "Metrics describe performance on the selected dataset split. They do not guarantee "
        "performance on new production images."
    )


# ---------------------------------------------------------------------
# Inspection history
# ---------------------------------------------------------------------

with history_tab:
    st.markdown('<p class="df-section">Saved inspection history</p>', unsafe_allow_html=True)
    recent_inspections = get_recent_inspections(limit=100)

    if not recent_inspections:
        st.info("No inspection records have been saved yet.")
    else:
        history_frame = pd.DataFrame(
            [
                {
                    "ID": item["id"],
                    "Timestamp (UTC)": item["inspection_timestamp_utc"],
                    "Image": item["image_filename"],
                    "Status": item["decision_label"],
                    "Defect detections": item["target_detection_count"],
                    "Total predictions": item["prediction_count"],
                    "Summary source": item["summary_source"],
                }
                for item in recent_inspections
            ]
        )
        st.dataframe(history_frame, use_container_width=True, hide_index=True)

        labels = {
            int(item["id"]): (
                f"#{item['id']} · {item['image_filename']} · {item['decision_label']}"
            )
            for item in recent_inspections
        }
        selected_id = st.selectbox(
            "Select an inspection record to export",
            options=list(labels),
            format_func=lambda value: labels[value],
        )

        if selected_id is not None:
            selected_report = get_inspection_report(selected_id)
            if selected_report:
                hist_col1, hist_col2 = st.columns(2)
                with hist_col1:
                    st.download_button(
                        "Download JSON report",
                        data=json.dumps(selected_report, indent=2),
                        file_name=f"dairyfusion_inspection_{selected_id}.json",
                        mime="application/json",
                        key=f"history_json_{selected_id}",
                        use_container_width=True,
                    )
                with hist_col2:
                    st.download_button(
                        "Download Markdown summary",
                        data=report_to_markdown(selected_report),
                        file_name=f"dairyfusion_inspection_{selected_id}.md",
                        mime="text/markdown",
                        key=f"history_md_{selected_id}",
                        use_container_width=True,
                    )
                with st.expander("View inspection JSON"):
                    st.json(selected_report)


# ---------------------------------------------------------------------
# Project overview
# ---------------------------------------------------------------------

with project_tab:
    st.markdown('<p class="df-section">Project objective</p>', unsafe_allow_html=True)
    st.write(
        "DairyFusion AI is a computer-vision and retrieval-augmented generation system "
        "for detecting and explaining visible yoghurt-cup classes from product images."
    )

    st.markdown('<p class="df-section">How the system works</p>', unsafe_allow_html=True)
    stages = [
        ("01", "Image input", "Upload one or more yoghurt-cup images."),
        ("02", "Object detection", "YOLO11 predicts class labels, confidence scores and bounding boxes."),
        ("03", "Knowledge retrieval", "The predicted classes are used to retrieve relevant defect references."),
        ("04", "Summary generation", "Retrieved context and model predictions are combined into an inspection summary."),
    ]
    for number, title, description in stages:
        left, right = st.columns([0.1, 0.9], vertical_alignment="top")
        with left:
            st.markdown(
                f'<div style="color:#147d78;font-weight:800;font-size:1.05rem;">{number}</div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(f"**{title}**")
            st.caption(description)

    st.divider()
    st.markdown("**Detection classes**")
    class_names = [
        "cup", "dustparticle", "eyelash", "foam", "hair", "insect",
        "overfill", "plasticparticle", "residue", "underfill",
        "waterbubble", "waterlayer",
    ]
    st.write(" · ".join(class_names))

    st.divider()
    
