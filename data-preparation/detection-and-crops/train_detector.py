from __future__ import annotations

import json
import os
from pathlib import Path

YOLO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "cache" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "detector_dataset" / "data.yaml"
MODEL_WEIGHTS = ROOT / "yolov8n.pt"
RUNS_DIR = ROOT / "detector_runs"
TRAIN_NAME = "yolov8n_adr_session_split"
TEST_NAME = "rq_independent_test"


def main() -> None:
    train_dir = RUNS_DIR / TRAIN_NAME
    test_dir = RUNS_DIR / TEST_NAME
    if train_dir.exists() or test_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing detector run: {train_dir} or {test_dir}"
        )
    if not MODEL_WEIGHTS.is_file():
        raise FileNotFoundError(MODEL_WEIGHTS)

    model = YOLO(str(MODEL_WEIGHTS))
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        patience=100,
        batch=16,
        imgsz=640,
        device=0,
        workers=8,
        project=str(RUNS_DIR),
        name=TRAIN_NAME,
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        seed=0,
        deterministic=True,
        cache=False,
        rect=False,
        cos_lr=False,
        close_mosaic=10,
        amp=True,
        plots=True,
        save=True,
        save_period=-1,
        verbose=True,
    )

    best_path = train_dir / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Training completed without best.pt: {best_path}")

    best_model = YOLO(str(best_path))
    metrics = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project=str(RUNS_DIR),
        name=TEST_NAME,
        exist_ok=False,
        plots=True,
        verbose=True,
    )

    serializable = {}
    for key, value in metrics.results_dict.items():
        try:
            serializable[key] = float(value)
        except (TypeError, ValueError):
            serializable[key] = str(value)
    serializable.update(
        {
            "evaluation_split": "RQ independent test",
            "checkpoint": str(best_path),
            "data_yaml": str(DATA_YAML),
        }
    )
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "rq_test_metrics.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(serializable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
