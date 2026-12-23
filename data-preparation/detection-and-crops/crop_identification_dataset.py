from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
YOLO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "cache" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
SOURCE_MANIFEST = ROOT / "manifests" / "detector_manifest.csv"
DETECTOR = ROOT / "detector_runs" / "yolov8n_adr_session_split" / "weights" / "best.pt"
OUTPUT = ROOT / "identification_dataset"
MANIFEST_OUT = ROOT / "manifests" / "identification_crop_manifest.csv"
FAILURES_OUT = ROOT / "audit" / "detection_failures.csv"
AUDIT_OUT = ROOT / "audit" / "identification_crop_audit.json"
REPRESENTATIVE_DIR = ROOT / "detector_runs" / "representative_detections"

CONFIDENCE = 0.25
IOU = 0.70
BATCH_SIZE = 16


def read_rows(path: Path) -> list[dict[str, str]]:
    # The materializer intentionally writes Excel-friendly UTF-8 with BOM.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_image(path: Path, image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for target in (OUTPUT, MANIFEST_OUT, FAILURES_OUT, AUDIT_OUT, REPRESENTATIVE_DIR):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing crop output: {target}")
    if not SOURCE_MANIFEST.is_file() or not DETECTOR.is_file():
        raise FileNotFoundError(f"Missing input: manifest={SOURCE_MANIFEST}, detector={DETECTOR}")

    rows = read_rows(SOURCE_MANIFEST)
    rows.sort(key=lambda row: ({"train": 0, "val": 1, "test": 2}[row["split"]], row["cow_id"], int(row["frame_index"])))
    model = YOLO(str(DETECTOR))

    crop_rows: list[dict] = []
    failures: list[dict] = []
    representative_written: set[tuple[str, str]] = set()
    for start in range(0, len(rows), BATCH_SIZE):
        batch_rows = rows[start : start + BATCH_SIZE]
        paths = [row["original_image"] for row in batch_rows]
        results = model.predict(
            source=paths,
            imgsz=640,
            conf=CONFIDENCE,
            iou=IOU,
            device=0,
            batch=BATCH_SIZE,
            verbose=False,
        )
        if len(results) != len(batch_rows):
            raise RuntimeError(f"Prediction/result count mismatch at batch {start}")

        for row, result in zip(batch_rows, results):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                failures.append({
                    "cow_id": row["cow_id"], "session": row["session"], "split": row["split"],
                    "frame_index": row["frame_index"], "original_image": row["original_image"],
                    "reason": "no_detection", "checkpoint": str(DETECTOR),
                })
                continue

            confidences = boxes.conf.detach().cpu()
            best_idx = int(confidences.argmax().item())
            confidence = float(confidences[best_idx].item())
            x1, y1, x2, y2 = [int(round(value)) for value in boxes.xyxy[best_idx].detach().cpu().tolist()]
            image = cv2.imread(row["original_image"], cv2.IMREAD_COLOR)
            if image is None:
                failures.append({
                    "cow_id": row["cow_id"], "session": row["session"], "split": row["split"],
                    "frame_index": row["frame_index"], "original_image": row["original_image"],
                    "reason": "image_read_error", "checkpoint": str(DETECTOR),
                })
                continue
            height, width = image.shape[:2]
            x1, x2 = max(0, min(x1, width - 1)), max(1, min(x2, width))
            y1, y2 = max(0, min(y1, height - 1)), max(1, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                failures.append({
                    "cow_id": row["cow_id"], "session": row["session"], "split": row["split"],
                    "frame_index": row["frame_index"], "original_image": row["original_image"],
                    "reason": "invalid_predicted_box", "checkpoint": str(DETECTOR),
                })
                continue

            output_name = Path(row["dataset_image"]).name
            crop_path = OUTPUT / row["split"] / row["cow_id"] / output_name
            write_image(crop_path, image[y1:y2, x1:x2])
            crop_rows.append({
                "cow_id": row["cow_id"], "source_category": row["source_category"],
                "session": row["session"], "source_video": row["source_video"],
                "frame_index": row["frame_index"], "split": row["split"],
                "original_image": row["original_image"], "crop_image": str(crop_path),
                "detection_confidence": f"{confidence:.8f}",
                "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                "detector_checkpoint": str(DETECTOR),
            })

            representative_key = (row["split"], row["cow_id"])
            if row["split"] in {"val", "test"} and representative_key not in representative_written:
                rep_path = REPRESENTATIVE_DIR / row["split"] / f"{row['cow_id']}.jpg"
                write_image(rep_path, result.plot())
                representative_written.add(representative_key)

        print(f"processed {min(start + BATCH_SIZE, len(rows))}/{len(rows)}", flush=True)

    crop_fields = [
        "cow_id", "source_category", "session", "source_video", "frame_index", "split",
        "original_image", "crop_image", "detection_confidence", "bbox_x1", "bbox_y1",
        "bbox_x2", "bbox_y2", "detector_checkpoint",
    ]
    failure_fields = ["cow_id", "session", "split", "frame_index", "original_image", "reason", "checkpoint"]
    write_rows(MANIFEST_OUT, crop_rows, crop_fields)
    write_rows(FAILURES_OUT, failures, failure_fields)

    expected = Counter(row["split"] for row in rows)
    successful = Counter(row["split"] for row in crop_rows)
    by_split_id: dict[str, Counter] = defaultdict(Counter)
    confidence_by_split: dict[str, list[float]] = defaultdict(list)
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    for row in crop_rows:
        by_split_id[row["split"]][row["cow_id"]] += 1
        confidence_by_split[row["split"]].append(float(row["detection_confidence"]))
        hashes_by_split[row["split"]].add(sha256(Path(row["crop_image"])))

    confidence_stats = {}
    for split, values in confidence_by_split.items():
        confidence_stats[split] = {
            "min": min(values), "mean": sum(values) / len(values), "max": max(values)
        }
    audit = {
        "detector_checkpoint": str(DETECTOR),
        "fixed_inference_thresholds": {"confidence": CONFIDENCE, "iou": IOU, "imgsz": 640},
        "expected_counts": dict(expected),
        "successful_crop_counts": dict(successful),
        "failure_counts": dict(Counter(row["split"] for row in failures)),
        "success_rate": {split: successful[split] / expected[split] for split in expected},
        "per_split_per_id_counts": {split: dict(sorted(counts.items())) for split, counts in by_split_id.items()},
        "ids_present": {split: len(counts) for split, counts in by_split_id.items()},
        "confidence_stats": confidence_stats,
        "exact_crop_hash_overlap": {
            "train_val": len(hashes_by_split["train"] & hashes_by_split["val"]),
            "train_test": len(hashes_by_split["train"] & hashes_by_split["test"]),
            "val_test": len(hashes_by_split["val"] & hashes_by_split["test"]),
        },
        "gt_fallback_used": False,
        "duplicate_aliases_included": False,
    }
    AUDIT_OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    missing_id_split = [split for split in ("train", "val", "test") if len(by_split_id[split]) != 40]
    low_success = [split for split in expected if successful[split] / expected[split] < 0.95]
    if missing_id_split or low_success:
        raise RuntimeError(
            f"Crop sufficiency check failed: missing 40-class coverage={missing_id_split}, success<95%={low_success}"
        )


if __name__ == "__main__":
    main()
