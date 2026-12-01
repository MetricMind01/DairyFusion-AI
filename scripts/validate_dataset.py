from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.data import validate_dataset
from dairyfusion.config import DATASET_YAML, REPORTS_DIR

if __name__ == "__main__":
    result = validate_dataset(DATASET_YAML)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "dataset_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for split, info in result["splits"].items():
        print(f"{split}: images={info.get('images',0)} labels={info.get('labels',0)} objects={info.get('objects',0)} valid={info.get('valid',False)}")
        if info.get("missing_labels"): print("  missing labels:", len(info["missing_labels"]))
        if info.get("invalid_rows"): print("  invalid rows:", len(info["invalid_rows"]))
    print("Overall valid:", result["valid"])
    raise SystemExit(0 if result["valid"] else 1)
