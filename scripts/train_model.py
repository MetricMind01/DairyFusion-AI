import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.training import train_yolo
from dairyfusion.config import DATASET_YAML

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 on DairyFusion yoghurt cup dataset.")
    parser.add_argument("--data", default=str(DATASET_YAML))
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained Ultralytics checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or CUDA device index")
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    train_yolo(Path(args.data), args.model, args.epochs, args.imgsz, args.batch, args.workers, args.device, args.patience)
    print("Training finished. Best checkpoint is copied to weights/best.pt when available.")
