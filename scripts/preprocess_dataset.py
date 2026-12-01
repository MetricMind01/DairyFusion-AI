import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.data import convert_dataset_zip

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DairyFusion source ZIP to YOLO detection format.")
    parser.add_argument("--input", required=True, help="Path to the original dataset ZIP")
    parser.add_argument("--output", default=str(ROOT / "data"), help="Output data directory")
    args = parser.parse_args()
    result = convert_dataset_zip(Path(args.input), Path(args.output))
    print(json.dumps(result, indent=2))
