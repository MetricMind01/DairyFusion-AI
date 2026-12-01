# DairyFusion AI

**Yoghurt Cup Defect Detection and Intelligent Summary Generation Using YOLOv11, Computer Vision, RAG, and Streamlit**

DairyFusion AI detects yoghurt-cup and defect classes from product images using **YOLOv11**, retrieves defect descriptions and inspection guidance from a structured knowledge base using **ChromaDB + SentenceTransformers** (with a TF-IDF fallback), generates grounded summaries using an **LLM (OpenAI)** or local template fallback, logs inspections to **SQLite**, and presents everything in an interactive **Streamlit** dashboard.

## Key Results

- **Dataset:** 489 images (`393` train, `69` validation, `27` test), 1,073 normalized objects across 12 classes (`cup` + 11 defect categories).
- **Validation performance (Epoch 50):** Precision `93.7%` · Recall `95.2%` · mAP@0.5 `97.9%` · mAP@0.5:0.95 `75.6%`.
- **Held-out test performance (`weights/best.pt`):** Precision `95.5%` · Recall `100.0%` · F1 `97.7%` · mAP@0.5 `100.0%` · mAP@0.5:0.95 `85.5%` *(note: `residue` and `underfill` have 0 instances in the 27-image test split)*.

## Project Structure

```text
DairyFusion_AI/
├── app.py                              # Streamlit web application
├── data/
│   ├── dataset.yaml                    # 12-class YOLO dataset configuration
│   ├── defect_knowledge_base.json      # Structured 12-class RAG knowledge base
│   ├── images/{train,val,test}/        # Dataset images
│   └── labels/{train,val,test}/        # Normalized YOLO labels
├── docs/
│   ├── ARCHITECTURE.md                 # System architecture and boundaries
│   └── PROJECT_REPORT.md               # Final evaluation report
├── reports/
│   ├── dataset_audit.md                # Dataset split & imbalance audit
│   ├── dataset_validation.json         # Automated dataset validation output
│   ├── model_metrics.json              # Held-out test evaluation metrics
│   ├── eda/                            # EDA charts, sample overlays, summary JSON
│   └── predictions/                    # Predicted test images with bounding boxes
├── scripts/
│   ├── validate_dataset.py             # Validate images, labels, and boxes
│   ├── run_eda.py                      # Generate EDA plots and summary
│   ├── build_knowledge_base.py         # Build/test ChromaDB vector store
│   ├── train_model.py                  # Train YOLOv11 on the dataset
│   └── evaluate_model.py               # Evaluate weights and save metrics
├── src/dairyfusion/
│   ├── config.py                       # Paths and 12 class definitions
│   ├── data.py                         # Normalization, validation, and EDA
│   ├── training.py                     # YOLOv11 training and evaluation
│   ├── inference.py                    # YOLO prediction wrapper
│   ├── knowledge.py                    # ChromaDB/SentenceTransformer + TF-IDF RAG
│   ├── summarizer.py                   # OpenAI + deterministic fallback summaries
│   ├── quality_control.py              # Advisory QC screening logic
│   ├── reporting.py                    # JSON & Markdown report builders
│   └── history.py                      # SQLite inspection history store
├── tests/                              # Pytest unit tests
├── weights/best.pt                     # Trained YOLOv11n checkpoint
└── requirements.txt
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Validate dataset & generate EDA
python scripts/validate_dataset.py
python scripts/run_eda.py

# 2. Build / verify RAG knowledge base
python scripts/build_knowledge_base.py

# 3. Evaluate trained model
python scripts/evaluate_model.py --weights weights/best.pt --split test

# 4. Run tests
pytest -v

# 5. Launch Streamlit dashboard
streamlit run app.py
```

## Optional OpenAI Configuration

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` if you want LLM-generated summaries (`gpt-4o-mini` by default). Without an API key, the system automatically uses a grounded local template built from the detections and retrieved knowledge-base context.
