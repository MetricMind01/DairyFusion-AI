from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
DATASET_YAML = DATA_DIR / "dataset.yaml"

WEIGHTS_DIR = ROOT / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "best.pt"

ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

CLASS_NAMES = [
    "cup",
    "dustparticle",
    "eyelash",
    "foam",
    "hair",
    "insect",
    "overfill",
    "plasticparticle",
    "residue",
    "underfill",
    "waterbubble",
    "waterlayer",
]


def load_dataset_config(path: Path = DATASET_YAML) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
