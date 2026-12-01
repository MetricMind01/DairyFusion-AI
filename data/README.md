# Dataset notes

This folder contains the supplied DairyFusion AI yoghurt-cup dataset, normalized into standard YOLO object-detection format.

- `images/{train,val,test}` contains the image splits.
- `labels/{train,val,test}` contains one YOLO `class_id x_center y_center width height` row per object.
- `dataset.yaml` points Ultralytics to all three splits and defines the 12 class names.

The source ZIP had a stale absolute Windows path in its YAML and mixed polygon rows with ordinary detection boxes. Polygon rows were converted to their tight enclosing axis-aligned bounding boxes; existing box rows were retained. The conversion summary is in `reports/label_conversion_report.json`.

No source images or object labels were intentionally omitted during conversion. Empty label files are retained for images with no annotations.
