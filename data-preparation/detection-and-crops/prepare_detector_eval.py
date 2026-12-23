"""Build YOLO evaluation views for the manuscript images."""

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
LABEL_ROOT = Path(os.environ["HANWOO_DETECTOR_LABELS_DIR"]).resolve()
CROPS = Path(os.environ["HANWOO_DETECTOR_CROPS_DIR"]).resolve()
OUT = ROOT / "detector_eval_data"
CONDITIONS = {
    "new_rq": ("incremental_test", "RQ"),
    "evening": ("corss-session robustness test", "NTS"),
}


def prepare():
    summary = {}
    for condition, (crop_split, source_token) in CONDITIONS.items():
        images_out = OUT / "images" / condition
        labels_out = OUT / "labels" / condition
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        count = 0
        for cow in range(41, 73):
            crop_dir = CROPS / crop_split / f"cow_{cow:04d}"
            original_dir = LABEL_ROOT / f"cow{cow}" / "images"
            xml_dir = LABEL_ROOT / f"cow{cow}" / "xmls"
            for crop in sorted(crop_dir.glob("*_yolo.jpg")):
                stem = crop.stem.removesuffix("_yolo")
                source = original_dir / f"{stem}.jpg"
                xml_path = xml_dir / f"{stem}.xml"
                if not source.is_file() or not xml_path.is_file():
                    raise FileNotFoundError(f"Missing image or XML: {stem}")
                annotation = ET.parse(xml_path).getroot()
                if source_token not in (annotation.findtext("folder") or ""):
                    raise ValueError(f"Recording split mismatch: {xml_path}")
                width = int(annotation.findtext("size/width"))
                height = int(annotation.findtext("size/height"))
                if Image.open(source).size != (width, height):
                    raise ValueError(f"Image dimensions disagree with XML: {source}")
                lines = []
                for obj in annotation.findall("object"):
                    box = obj.find("bndbox")
                    x1 = float(box.findtext("xmin"))
                    y1 = float(box.findtext("ymin"))
                    x2 = float(box.findtext("xmax"))
                    y2 = float(box.findtext("ymax"))
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError(f"Invalid bounding box: {xml_path}")
                    lines.append(f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
                if not lines:
                    raise ValueError(f"Unlabeled image: {xml_path}")
                linked = images_out / f"{stem}.jpg"
                if not linked.exists():
                    shutil.copy2(source, linked)
                (labels_out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                count += 1
        summary[condition] = count
    if summary != {"new_rq": 992, "evening": 1026}:
        raise ValueError(f"Unexpected split counts: {summary}")
    yaml = f"path: {OUT.as_posix()}\ntrain: images/new_rq\nval: images/new_rq\ntest: images/evening\nnc: 1\nnames: ['cattle_face']\n"
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    (OUT / "manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    prepare()
