from __future__ import annotations

import csv
import os
import hashlib
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


SOURCE_ROOT = Path(os.environ["HANWOO_RAW_DATA_DIR"]).resolve()
OUTPUT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = OUTPUT_ROOT / "detector_dataset"

CATEGORY_RANGES = {
    "Cow": range(1, 27),
    "LMD": range(27, 36),
    "Bulls and Calves": range(36, 41),
}

# Exact duplicate aliases confirmed by SHA-256 during the source audit.
EXCLUDED_DUPLICATE_FOLDERS = {
    "32_ID_ADR_cpu": "32_99_ADR_cpu",
    "33_ID_ADR_cpu": "33_95_ADR_cpu",
}

MANIFEST_FIELDS = [
    "cow_id",
    "source_category",
    "session",
    "source_video",
    "frame_index",
    "original_image",
    "source_xml",
    "dataset_image",
    "dataset_label",
    "split",
    "image_sha256",
    "width",
    "height",
    "bbox_count",
    "original_object_names",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_index_from_xml(root: ET.Element, fallback_name: str) -> int:
    declared = root.findtext("filename") or fallback_name
    matches = re.findall(r"\d+", declared)
    if not matches:
        matches = re.findall(r"\d+", fallback_name)
    if not matches:
        raise ValueError(f"Cannot infer frame index from {declared!r} / {fallback_name!r}")
    return int(matches[-1])


def parse_xml(xml_path: Path, image_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    with Image.open(image_path) as image:
        actual_width, actual_height = image.size

    xml_width = int(root.findtext("size/width", str(actual_width)))
    xml_height = int(root.findtext("size/height", str(actual_height)))
    if (xml_width, xml_height) != (actual_width, actual_height):
        raise ValueError(
            f"Image/XML size mismatch: {image_path} actual={actual_width}x{actual_height} "
            f"xml={xml_width}x{xml_height}"
        )

    boxes = []
    object_names = []
    for obj in root.findall("object"):
        object_names.append(obj.findtext("name", ""))
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = max(0.0, min(float(bbox.findtext("xmin")), actual_width - 1.0))
        ymin = max(0.0, min(float(bbox.findtext("ymin")), actual_height - 1.0))
        xmax = max(1.0, min(float(bbox.findtext("xmax")), float(actual_width)))
        ymax = max(1.0, min(float(bbox.findtext("ymax")), float(actual_height)))
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid bbox in {xml_path}: {(xmin, ymin, xmax, ymax)}")
        boxes.append((xmin, ymin, xmax, ymax))

    if not boxes:
        raise ValueError(f"No usable bbox in {xml_path}")

    return {
        "frame_index": frame_index_from_xml(root, xml_path.stem),
        "width": actual_width,
        "height": actual_height,
        "boxes": boxes,
        "object_names": sorted(set(object_names)),
    }


def discover_sources() -> tuple[list[dict], list[dict]]:
    sources: list[dict] = []
    excluded: list[dict] = []

    for category, valid_ids in CATEGORY_RANGES.items():
        image_root = SOURCE_ROOT / category / "img"
        if not image_root.is_dir():
            raise FileNotFoundError(image_root)
        for folder in sorted(path for path in image_root.iterdir() if path.is_dir()):
            match = re.match(r"^(\d+)_.*_(ADR|RQ)(?:_|$)", folder.name, flags=re.IGNORECASE)
            if not match:
                continue
            numeric_id = int(match.group(1))
            session = match.group(2).upper()
            if numeric_id not in valid_ids:
                raise ValueError(f"Unexpected ID {numeric_id} under {category}: {folder}")
            if folder.name in EXCLUDED_DUPLICATE_FOLDERS:
                canonical = folder.parent / EXCLUDED_DUPLICATE_FOLDERS[folder.name]
                excluded.append(
                    {
                        "excluded_folder": str(folder),
                        "canonical_folder": str(canonical),
                        "reason": "confirmed_exact_duplicate_alias",
                    }
                )
                continue
            sources.append(
                {
                    "category": category,
                    "cow_id": f"cow_{numeric_id:04d}",
                    "session": session,
                    "folder": folder,
                }
            )
    return sources, excluded


def collect_records(sources: list[dict]) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    excluded: list[dict] = []
    seen_hashes: dict[str, Path] = {}

    for source in sources:
        folder: Path = source["folder"]
        candidates: list[dict] = []
        for xml_path in sorted(folder.glob("*.xml")):
            image_path = xml_path.with_suffix(".jpg")
            if not image_path.is_file():
                excluded.append(
                    {
                        "path": str(xml_path),
                        "reason": "missing_matching_jpg",
                    }
                )
                continue
            parsed = parse_xml(xml_path, image_path)
            file_hash = sha256(image_path)
            if file_hash in seen_hashes:
                excluded.append(
                    {
                        "path": str(image_path),
                        "canonical_path": str(seen_hashes[file_hash]),
                        "reason": "duplicate_image_sha256",
                    }
                )
                continue
            seen_hashes[file_hash] = image_path
            candidates.append(
                {
                    **source,
                    **parsed,
                    "original_image": image_path,
                    "source_xml": xml_path,
                    "image_sha256": file_hash,
                }
            )

        candidates.sort(key=lambda row: (row["frame_index"], row["original_image"].name))
        if not candidates:
            raise RuntimeError(f"No labeled images found in {folder}")

        if source["session"] == "ADR":
            train_count = int(math.floor(len(candidates) * 0.8))
            train_count = max(1, min(train_count, len(candidates) - 1))
            for index, record in enumerate(candidates):
                record["split"] = "train" if index < train_count else "val"
        else:
            for record in candidates:
                record["split"] = "test"
        records.extend(candidates)

    return records, excluded


def write_dataset(records: list[dict]) -> None:
    for split in ("train", "val", "test"):
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=False)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=False)

    manifest_rows = []
    emitted_paths: set[Path] = set()
    for record in records:
        category_slug = re.sub(r"[^a-z0-9]+", "_", record["category"].lower()).strip("_")
        source_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", record["folder"].name)
        source_file_slug = re.sub(
            r"[^A-Za-z0-9_-]+", "_", record["original_image"].stem
        ).strip("_")
        basename = (
            f"{record['cow_id']}__{category_slug}__{source_slug}"
            f"__frame_{record['frame_index']:05d}__src_{source_file_slug}"
        )
        image_out = DATASET_ROOT / "images" / record["split"] / f"{basename}.jpg"
        label_out = DATASET_ROOT / "labels" / record["split"] / f"{basename}.txt"
        if image_out in emitted_paths:
            raise RuntimeError(f"Duplicate output path detected: {image_out}")
        emitted_paths.add(image_out)
        shutil.copy2(record["original_image"], image_out)

        lines = []
        for xmin, ymin, xmax, ymax in record["boxes"]:
            x_center = ((xmin + xmax) / 2.0) / record["width"]
            y_center = ((ymin + ymax) / 2.0) / record["height"]
            width = (xmax - xmin) / record["width"]
            height = (ymax - ymin) / record["height"]
            lines.append(f"0 {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}")
        label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

        manifest_rows.append(
            {
                "cow_id": record["cow_id"],
                "source_category": record["category"],
                "session": record["session"],
                "source_video": record["folder"].name + ".mp4",
                "frame_index": record["frame_index"],
                "original_image": str(record["original_image"]),
                "source_xml": str(record["source_xml"]),
                "dataset_image": str(image_out),
                "dataset_label": str(label_out),
                "split": record["split"],
                "image_sha256": record["image_sha256"],
                "width": record["width"],
                "height": record["height"],
                "bbox_count": len(record["boxes"]),
                "original_object_names": "|".join(record["object_names"]),
            }
        )

    manifest_path = OUTPUT_ROOT / "manifests" / "detector_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    data_yaml = (
        f"path: {DATASET_ROOT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 1\n"
        "names: ['cattle_face']\n"
    )
    (DATASET_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")

    actual_image_count = sum(1 for _ in (DATASET_ROOT / "images").rglob("*.jpg"))
    actual_label_count = sum(1 for _ in (DATASET_ROOT / "labels").rglob("*.txt"))
    if actual_image_count != len(records) or actual_label_count != len(records):
        raise RuntimeError(
            "Materialized dataset count mismatch: "
            f"records={len(records)} images={actual_image_count} labels={actual_label_count}"
        )


def audit(records: list[dict], excluded_sources: list[dict], excluded_images: list[dict]) -> dict:
    split_counts = Counter(row["split"] for row in records)
    session_counts = Counter(row["session"] for row in records)
    id_by_split: dict[str, Counter] = defaultdict(Counter)
    videos_by_split: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    for row in records:
        id_by_split[row["split"]][row["cow_id"]] += 1
        videos_by_split[row["split"]].add(str(row["folder"]))
        hashes_by_split[row["split"]].add(row["image_sha256"])

    expected_ids = {f"cow_{number:04d}" for number in range(1, 41)}
    overlap = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap[f"{left}_{right}_hash_overlap"] = len(hashes_by_split[left] & hashes_by_split[right])
        overlap[f"{left}_{right}_source_video_overlap"] = len(videos_by_split[left] & videos_by_split[right])

    # Train/validation intentionally share each ADR source video; test must share none.
    report = {
        "source_root": str(SOURCE_ROOT),
        "dataset_root": str(DATASET_ROOT),
        "split_counts": dict(split_counts),
        "session_counts": dict(session_counts),
        "ids_by_split": {split: sorted(counts) for split, counts in id_by_split.items()},
        "per_id_counts": {split: dict(sorted(counts.items())) for split, counts in id_by_split.items()},
        "missing_ids": {
            split: sorted(expected_ids - set(counts)) for split, counts in id_by_split.items()
        },
        "unexpected_ids": {
            split: sorted(set(counts) - expected_ids) for split, counts in id_by_split.items()
        },
        "overlap": overlap,
        "excluded_duplicate_sources": excluded_sources,
        "excluded_images": excluded_images,
        "rules": {
            "ADR": "chronological per source video; floor(80%) train, remainder validation",
            "RQ": "100% independent test",
            "detection_class": "single class: cattle_face",
        },
    }
    return report


def main() -> None:
    if DATASET_ROOT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing dataset: {DATASET_ROOT}. "
            "Choose a new output directory or remove it explicitly."
        )

    sources, excluded_sources = discover_sources()
    records, excluded_images = collect_records(sources)
    write_dataset(records)
    report = audit(records, excluded_sources, excluded_images)

    audit_dir = OUTPUT_ROOT / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "detector_dataset_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (audit_dir / "duplicate_exclusions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["excluded_folder", "canonical_folder", "reason"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(excluded_sources)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
