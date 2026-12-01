# DairyFusion AI — Project Report

## Problem Statement
Manual yoghurt-cup inspection can be inconsistent and time-consuming, while standard object detectors only return class labels and bounding boxes without operational context. This project builds an end-to-end Computer Vision and Retrieval-Augmented Generation (RAG) visual inspection system that detects 12 yoghurt-cup and defect classes, retrieves relevant defect documentation via semantic search, generates grounded summaries, and surfaces results in an interactive Streamlit dashboard.

## Objectives
- Normalize and validate the annotated YOLO dataset across train, validation, and test splits.
- Perform Exploratory Data Analysis (EDA) on class distribution, box dimensions, and defect locations.
- Train a YOLOv11 object detector across 12 labelled classes (target ≥ 75% accuracy).
- Evaluate model performance using Precision, Recall, F1-score, and mAP.
- Build a structured 12-class defect knowledge base and semantic retrieval pipeline using ChromaDB + SentenceTransformers (with TF-IDF fallback).
- Generate grounded natural-language inspection summaries using an LLM (OpenAI) or deterministic template fallback.
- Deliver an interactive Streamlit application with advisory quality-control screening, SQLite inspection history, analytics visualizations, and downloadable JSON/Markdown/ZIP reports.

## Dataset & Preprocessing
- **Total images:** 489 (`393` train, `69` validation, `27` test)
- **Total normalized objects:** 1,073 (`864` train, `155` validation, `54` test)
- **Classes (12):** `cup` (package reference object, 489 instances) and 11 defect classes (`plasticparticle` 88, `residue` 80, `foam` 67, `insect` 67, `waterbubble` 62, `dustparticle` 58, `hair` 49, `eyelash` 36, `waterlayer` 36, `underfill` 21, `overfill` 20).
- **Annotation normalization:** 566 polygon annotation rows were converted into tight axis-aligned bounding boxes and 507 box rows were retained with 0 invalid rows (see `reports/label_conversion_report.json` and `reports/dataset_validation.json`).
- **Augmentation:** YOLOv11 training applies Mosaic (`1.0`), horizontal flip (`0.5`), scale (`0.5`), translation (`0.1`), RandAugment, HSV jitter, and random erasing (`0.4`) (see `runs/detect/dairyfusion_yolo11/args.yaml`).
- **EDA artifacts:** Saved in `reports/eda/` (`class_distribution.png`, `defect_class_distribution.png`, `box_location_heatmap.png`, `box_dimensions.png`, `annotated_sample_*.jpg`, `dataset_summary.json`).

## Methodology
1. Dataset validation and polygon-to-box normalization (`src/dairyfusion/data.py`).
2. Exploratory analysis of class imbalance, spatial distribution, and bounding-box dimensions (`scripts/run_eda.py`).
3. YOLOv11n transfer-learning training for 50 epochs (`imgsz=416`, `device=mps`) (`scripts/train_model.py`).
4. Evaluation on validation and held-out test splits (`scripts/evaluate_model.py`, `reports/model_metrics.json`).
5. Knowledge-base indexing with `sentence-transformers/all-MiniLM-L6-v2` and persistent ChromaDB (`artifacts/chroma/`, `scripts/build_knowledge_base.py`).
6. Grounded defect summary generation via OpenAI `gpt-4o-mini` with local template fallback (`src/dairyfusion/summarizer.py`).
7. Interactive Streamlit application with advisory QC screening, SQLite history, and report exports (`app.py`).

## Results

### Aggregate Detection Metrics (Target: ≥ 75%)

| Split | Images | Objects | Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation (Epoch 50) | 69 | 155 | 93.7% | 95.2% | 94.4% | 97.9% | 75.6% |
| Held-out Test (`best.pt`) | 27 | 54 | 95.5% | 100.0% | 97.7% | 100.0% | 85.5% |

### Per-Class Held-Out Test Performance (`reports/model_metrics.json`)

| Class | Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| `cup` | 99.2% | 100.0% | 99.6% | 100.0% | 100.0% |
| `dustparticle` | 99.0% | 100.0% | 99.5% | 100.0% | 78.9% |
| `eyelash` | 96.4% | 100.0% | 98.2% | 100.0% | 80.0% |
| `foam` | 94.2% | 100.0% | 97.0% | 100.0% | 82.5% |
| `hair` | 92.4% | 100.0% | 96.1% | 100.0% | 87.1% |
| `insect` | 98.2% | 100.0% | 99.1% | 100.0% | 71.1% |
| `overfill` | 87.3% | 100.0% | 93.2% | 100.0% | 90.0% |
| `plasticparticle` | 98.8% | 100.0% | 99.4% | 100.0% | 82.5% |
| `waterbubble` | 93.7% | 100.0% | 96.8% | 100.0% | 92.5% |
| `waterlayer` | 95.5% | 100.0% | 97.7% | 100.0% | 90.6% |

> **Note:** The held-out test split contains 0 labelled instances of `residue` and `underfill`, so test metrics do not measure those two classes. On the 69-image validation split (which includes 16 `residue` and 5 `underfill` instances), overall mAP@0.5 reached **97.9%**.

### Visual Artifacts
- Training curves: `runs/detect/dairyfusion_yolo11/results.png`
- Test confusion matrix & PR curve: `runs/detect/val-2/confusion_matrix.png`, `runs/detect/val-2/BoxPR_curve.png`
- Predicted test images with bounding boxes and confidence scores: `reports/predictions/` (27 annotated test images)

## Limitations
- The test split is small (27 images) and lacks `residue` and `underfill` examples.
- Converting source polygon annotations to enclosing boxes discards fine contour shapes.
- Image-only predictions provide visual decision support and cannot establish root cause, microbial contamination, or food safety; human quality-control verification remains mandatory.
