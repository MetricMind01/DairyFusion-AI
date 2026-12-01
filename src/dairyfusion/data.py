from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError
import yaml

from .config import CLASS_NAMES


def _load_dataset_config(dataset_yaml: str | Path) -> tuple[dict[str, Any], Path]:
    """Load YOLO dataset settings and resolve its dataset root."""
    config_path = Path(dataset_yaml).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    dataset_root = Path(config.get("path", config_path.parent))
    if not dataset_root.is_absolute():
        candidate = (config_path.parent / dataset_root).resolve()
        if candidate.is_dir():
            dataset_root = candidate
        else:
            dataset_root = (config_path.parent.parent / dataset_root).resolve()

    return config, dataset_root


def _class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names", CLASS_NAMES)

    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]

    return [str(name) for name in names]


def _split_directories(config: dict[str, Any], dataset_root: Path) -> dict[str, Path]:
    directories = {}

    for split in ("train", "val", "test"):
        image_entry = config.get(split)
        if not image_entry:
            continue

        image_path = Path(image_entry)
        if not image_path.is_absolute():
            image_path = (dataset_root / image_path).resolve()

        directories[split] = image_path

    return directories


def _label_directory(image_directory: Path) -> Path:
    """Convert the conventional YOLO images path to its labels path."""
    parts = list(image_directory.parts)

    for index, part in enumerate(parts):
        if part == "images":
            parts[index] = "labels"
            return Path(*parts)

    return image_directory.parent.parent / "labels" / image_directory.name


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in extensions)


def _read_yolo_labels(label_path: Path, class_count: int) -> list[tuple[int, float, float, float, float]]:
    """Read valid YOLO rows: class, centre-x, centre-y, width, height."""
    rows = []

    if not label_path.is_file():
        return rows

    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        values = line.split()
        if len(values) != 5:
            continue

        try:
            class_id = int(float(values[0]))
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError:
            continue

        if not 0 <= class_id < class_count:
            continue
        if not all(np.isfinite(value) for value in (x_center, y_center, width, height)):
            continue
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
            continue
        if not (0 < width <= 1 and 0 < height <= 1):
            continue

        rows.append((class_id, x_center, y_center, width, height))

    return rows


def create_eda(
    dataset_yaml: str | Path,
    output_directory: str | Path,
) -> dict[str, Any]:
    """
    Analyse a YOLO detection dataset and save summary charts.

    The source images and label files are read only. No dataset files are
    moved, renamed, resized, or rewritten.
    """
    config, dataset_root = _load_dataset_config(dataset_yaml)
    class_names = _class_names(config)
    split_directories = _split_directories(config, dataset_root)

    if not split_directories:
        raise ValueError("No train, val, or test image paths were found in dataset.yaml")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    split_summary: dict[str, dict[str, int]] = {}
    total_counts = Counter()
    defect_counts = Counter()
    test_counts = Counter()
    box_centres: list[tuple[float, float]] = []
    box_sizes: list[tuple[float, float]] = []
    total_images = 0
    total_objects = 0

    for split, image_directory in split_directories.items():
        images = _image_files(image_directory)
        label_directory = _label_directory(image_directory)
        split_counts = Counter()
        split_objects = 0

        for image_path in images:
            label_path = label_directory / f"{image_path.stem}.txt"
            rows = _read_yolo_labels(label_path, len(class_names))

            for class_id, x_center, y_center, width, height in rows:
                split_counts[class_id] += 1
                total_counts[class_id] += 1
                if split == "test":
                    test_counts[class_id] += 1
                split_objects += 1
                total_objects += 1

                if class_names[class_id].lower() != "cup":
                    defect_counts[class_id] += 1

                box_centres.append((x_center, y_center))
                box_sizes.append((width, height))

        split_summary[split] = {
            "images": len(images),
            "labels": sum(1 for image in images if (label_directory / f"{image.stem}.txt").is_file()),
            "objects": split_objects,
        }
        total_images += len(images)

    summary = {
        "total_images": total_images,
        "total_objects": total_objects,
        "total_classes": len(class_names),
        "class_names": class_names,
        "splits": split_summary,
        "class_distribution": {
            name: int(total_counts[class_id])
            for class_id, name in enumerate(class_names)
        },
        "defect_class_distribution": {
            name: int(defect_counts[class_id])
            for class_id, name in enumerate(class_names)
            if name.lower() != "cup"
        },
        "classes_without_test_instances": [
            name for class_id, name in enumerate(class_names)
            if test_counts[class_id] == 0
        ],
    }

    (output_directory / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # All classes, including the cup class.
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(class_names, [total_counts[index] for index in range(len(class_names))])
    ax.set_title("Class Distribution Across Dataset")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of objects")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_directory / "class_distribution.png", dpi=160)
    plt.close(fig)

    # Defect classes only; the cup class is excluded.
    defect_names = [name for name in class_names if name.lower() != "cup"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(defect_names, [defect_counts[class_names.index(name)] for name in defect_names])
    ax.set_title("Defect Class Distribution")
    ax.set_xlabel("Defect class")
    ax.set_ylabel("Number of objects")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_directory / "defect_class_distribution.png", dpi=160)
    plt.close(fig)

    # Normalized YOLO centre coordinates make images of different sizes comparable.
    fig, ax = plt.subplots(figsize=(7, 6))
    if box_centres:
        x_values, y_values = zip(*box_centres)
        ax.hist2d(x_values, y_values, bins=20, range=[[0, 1], [0, 1]], cmap="viridis")
        fig.colorbar(ax.collections[0], ax=ax, label="Bounding-box count")
    ax.set_title("Bounding-box Centre Locations")
    ax.set_xlabel("Normalized centre X")
    ax.set_ylabel("Normalized centre Y")
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    fig.tight_layout()
    fig.savefig(output_directory / "box_location_heatmap.png", dpi=160)
    plt.close(fig)

    # Width and height are normalized to image dimensions.
    fig, ax = plt.subplots(figsize=(7, 6))
    if box_sizes:
        widths, heights = zip(*box_sizes)
        ax.scatter(widths, heights, alpha=0.55)
    ax.set_title("Bounding-box Dimensions")
    ax.set_xlabel("Normalized width")
    ax.set_ylabel("Normalized height")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output_directory / "box_dimensions.png", dpi=160)
    plt.close(fig)

    return summary


def _validate_box_row(
    line: str, class_count: int
) -> tuple[int, float, float, float, float] | None:
    """Parse and validate a single normalized YOLO bounding-box row."""
    values = line.split()
    if len(values) != 5:
        return None
    try:
        class_id = int(float(values[0]))
        x_center, y_center, width, height = map(float, values[1:])
    except ValueError:
        return None

    if not 0 <= class_id < class_count:
        return None
    if not all(np.isfinite(val) for val in (x_center, y_center, width, height)):
        return None
    if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
        return None
    if not (0 < width <= 1 and 0 < height <= 1):
        return None
    return class_id, x_center, y_center, width, height


def validate_dataset(dataset_yaml: str | Path) -> dict[str, Any]:
    """Validate image readability, label pairing, class IDs, and normalized boxes."""
    config, dataset_root = _load_dataset_config(dataset_yaml)
    class_names = _class_names(config)
    split_directories = _split_directories(config, dataset_root)

    if not split_directories:
        raise ValueError("No train, val, or test image paths were found in dataset.yaml")

    splits_report: dict[str, Any] = {}
    overall_valid = True

    for split, image_directory in split_directories.items():
        label_directory = _label_directory(image_directory)
        images = _image_files(image_directory)
        class_counts: Counter[str] = Counter({name: 0 for name in class_names})
        missing_labels: list[str] = []
        invalid_rows: list[dict[str, Any]] = []
        unreadable_images: list[str] = []
        images_without_objects = 0
        labels_found = 0
        total_objects = 0

        for image_path in images:
            try:
                with Image.open(image_path) as img:
                    img.verify()
            except (OSError, UnidentifiedImageError):
                unreadable_images.append(str(image_path))

            label_path = label_directory / f"{image_path.stem}.txt"
            if not label_path.is_file():
                missing_labels.append(str(label_path))
                continue

            labels_found += 1
            file_objects = 0
            for line_num, raw_line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parsed = _validate_box_row(stripped, len(class_names))
                if parsed is None:
                    invalid_rows.append(
                        {"file": str(label_path), "line": line_num, "row": stripped}
                    )
                    continue
                class_id = parsed[0]
                class_counts[class_names[class_id]] += 1
                file_objects += 1
                total_objects += 1

            if file_objects == 0:
                images_without_objects += 1

        split_valid = (
            len(images) > 0
            and len(missing_labels) == 0
            and len(invalid_rows) == 0
            and len(unreadable_images) == 0
        )
        overall_valid = overall_valid and split_valid

        splits_report[split] = {
            "image_dir": str(image_directory),
            "label_dir": str(label_directory),
            "images": len(images),
            "labels": labels_found,
            "objects": total_objects,
            "class_counts": {name: int(class_counts[name]) for name in class_names},
            "images_without_objects": images_without_objects,
            "missing_labels": missing_labels,
            "invalid_rows": invalid_rows,
            "unreadable_images": unreadable_images,
            "valid": split_valid,
        }

    return {
        "yaml": str(Path(dataset_yaml).resolve()),
        "classes": class_names,
        "splits": splits_report,
        "valid": overall_valid,
    }


def _polygon_to_bbox(values: list[str], class_count: int) -> tuple[int, float, float, float, float] | None:
    """Convert a normalized YOLO polygon row to a tight enclosing YOLO box."""
    if len(values) < 7 or (len(values) - 1) % 2 != 0:
        return None
    try:
        class_id = int(float(values[0]))
        coords = [float(v) for v in values[1:]]
    except ValueError:
        return None
    if not 0 <= class_id < class_count or not all(np.isfinite(c) for c in coords):
        return None

    xs = [min(1.0, max(0.0, x)) for x in coords[0::2]]
    ys = [min(1.0, max(0.0, y)) for y in coords[1::2]]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0 or height <= 0:
        return None
    return class_id, (x_min + x_max) / 2.0, (y_min + y_max) / 2.0, width, height


def convert_dataset_zip(zip_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Normalize a source DairyFusion ZIP archive into standard 3-split YOLO format."""
    zip_path = Path(zip_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"Source dataset ZIP not found: {zip_path}")

    staging_dir = output_dir / "_staging_extract"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    report: dict[str, Any] = {}
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(staging_dir)

        split_candidates = {
            "train": ["train_balanced/train_balanced", "train_balanced", "train"],
            "val": ["val_balanced/val_balanced", "val_balanced", "valid", "val"],
            "test": ["test/test", "test"],
        }

        for split, candidates in split_candidates.items():
            src_split_dir = None
            for rel in candidates:
                matches = list(staging_dir.glob(rel)) or list(staging_dir.glob(f"*/{rel}"))
                if matches and matches[0].is_dir():
                    src_split_dir = matches[0]
                    break
            if src_split_dir is None:
                continue

            src_images_dir = src_split_dir / "images" if (src_split_dir / "images").is_dir() else src_split_dir
            src_labels_dir = src_split_dir / "labels" if (src_split_dir / "labels").is_dir() else src_split_dir

            out_images_dir = output_dir / "images" / split
            out_labels_dir = output_dir / "labels" / split
            out_images_dir.mkdir(parents=True, exist_ok=True)
            out_labels_dir.mkdir(parents=True, exist_ok=True)

            images = _image_files(src_images_dir)
            polygons_converted = 0
            boxes_kept = 0
            invalid_rows = 0
            total_objects = 0
            class_counts: Counter[int] = Counter()

            for image_path in images:
                shutil.copy2(image_path, out_images_dir / image_path.name)
                src_label = src_labels_dir / f"{image_path.stem}.txt"
                dst_label = out_labels_dir / f"{image_path.stem}.txt"
                normalized_lines: list[str] = []

                if src_label.is_file():
                    for raw_line in src_label.read_text(encoding="utf-8").splitlines():
                        tokens = raw_line.split()
                        if not tokens:
                            continue
                        box = _validate_box_row(raw_line, len(CLASS_NAMES))
                        if box is not None:
                            boxes_kept += 1
                        else:
                            box = _polygon_to_bbox(tokens, len(CLASS_NAMES))
                            if box is not None:
                                polygons_converted += 1
                            else:
                                invalid_rows += 1
                                continue
                        cid, xc, yc, w, h = box
                        class_counts[cid] += 1
                        total_objects += 1
                        normalized_lines.append(f"{cid} {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}")

                dst_label.write_text(
                    "\n".join(normalized_lines) + ("\n" if normalized_lines else ""),
                    encoding="utf-8",
                )

            report[split] = {
                "images": len(images),
                "labels": len(images),
                "objects": total_objects,
                "polygons_converted": polygons_converted,
                "boxes_kept": boxes_kept,
                "invalid_rows": invalid_rows,
                "class_counts": {str(k): int(v) for k, v in class_counts.items()},
                "class_counts_by_name": {
                    name: int(class_counts[idx]) for idx, name in enumerate(CLASS_NAMES)
                },
            }

        dataset_yaml = {
            "path": str(output_dir),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(CLASS_NAMES),
            "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
        }
        (output_dir / "dataset.yaml").write_text(
            yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return report
