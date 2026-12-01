import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.training import evaluate_yolo
from dairyfusion.config import DEFAULT_WEIGHTS, DATASET_YAML

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO weights on the held-out test split.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--data", default=str(DATASET_YAML))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    print(json.dumps(evaluate_yolo(Path(args.weights), Path(args.data), args.split), indent=2))
