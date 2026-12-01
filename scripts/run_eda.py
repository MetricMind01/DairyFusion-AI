import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.data import create_eda
from dairyfusion.config import DATASET_YAML, REPORTS_DIR

if __name__ == "__main__":
    result = create_eda(DATASET_YAML, REPORTS_DIR / "eda")
    print(json.dumps(result, indent=2))
