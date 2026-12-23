"""Evaluate the retained YOLOv8n detector on new-cattle RQ and NTS frames."""

import json
import os
from pathlib import Path

YOLO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "cache" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HANWOO_DETECTOR_EVAL_DATA", str(ROOT / "detector_eval_data"))).resolve()
OUT = ROOT / "detector_eval_results"
WEIGHTS = Path(os.environ.get("HANWOO_DETECTOR_WEIGHTS", str(ROOT.parents[1] / "data-preparation" / "detection-and-crops" / "detector_runs" / "yolov8n_adr_session_split" / "weights" / "best.pt"))).resolve()


def main():
    if not WEIGHTS.is_file() or not (DATA / "data.yaml").is_file():
        raise FileNotFoundError("Detector checkpoint or prepared evaluation data is missing")
    model = YOLO(str(WEIGHTS))
    results = {}
    for condition, split, expected in (("new_rq", "val", 992), ("evening", "test", 1026)):
        count = len(list((DATA / "images" / condition).glob("*.jpg")))
        labels = len(list((DATA / "labels" / condition).glob("*.txt")))
        if (count, labels) != (expected, expected):
            raise ValueError(f"Unexpected {condition} images/labels: {count}/{labels}")
        metrics = model.val(
            data=str(DATA / "data.yaml"), split=split, imgsz=640, batch=8,
            device=0, workers=0, plots=False, save_json=False,
            project=str(OUT), name=condition, exist_ok=True, verbose=False,
        )
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        results[condition] = {
            "images": count,
            "precision": precision,
            "recall": recall,
            "f1_from_precision_recall": 2 * precision * recall / (precision + recall),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "weight_file": str(WEIGHTS),
        }
        print(condition, results[condition], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
