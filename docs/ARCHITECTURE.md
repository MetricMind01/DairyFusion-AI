# System architecture

```text
Image upload
    |
    v
YOLOv11 inference --------------------> Annotated image + boxes + class + confidence
    |                                                        |
    |                                                        v
    +---- predicted class query ----> Defect knowledge base / vector retrieval
                                                             |
                                                             v
                                           Retrieved class descriptions + guidance
                                                             |
                                                             v
                                         OpenAI summary (optional) / local template
                                                             |
                                                             v
                                              Streamlit UI + JSON/Markdown report
```

## Components

1. **Dataset preparation:** reads the source YOLO archive, checks annotation rows, converts polygon rows into tight enclosing bounding boxes, and writes a standard three-split detection dataset.
2. **EDA:** summarizes label frequencies, box centres and sizes, and saves annotated sample images.
3. **Detection:** Ultralytics YOLOv11 transfer learning and inference; each prediction includes class, score, and pixel-space bounding box.
4. **Retrieval:** defect reference documents are embedded with SentenceTransformers and persisted in Chroma when available. TF-IDF cosine similarity is used as a local fallback.
5. **Generation:** an optional LLM converts predictions plus retrieved context into readable text. A deterministic template is used without an API key.
6. **Application:** Streamlit presents the evidence and allows JSON/Markdown export.

## Data and model boundaries

- The detector is the source of predicted classes and locations.
- The retrieval layer supplies descriptions and inspection guidance; it does not add detections.
- The summary layer is instructed to treat predictions as uncertain model outputs and avoid unsupported causes or safety conclusions.
- Human inspection remains the final quality-control authority.
