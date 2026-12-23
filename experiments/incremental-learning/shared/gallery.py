"""Build registered-image galleries and retained exemplar lists."""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

def base_gallery(old_rows: list[dict]):
    """Use the three registered initial images per identity as the gallery."""
    return [(r["image_path"], int(r["model_class_index"]), "gallery") for r in old_rows]

def base_memory_rows(cfg: Config, old_rows: list[dict], base_manifest: list[dict]) -> list[dict]:
    """Select retained initial images from the crosswalk and training manifest."""
    k = cfg.base_memory_per_id
    if k == 0:
        return []
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in old_rows:
        groups[row["physical_cow_id"]].append(row)
    train_by_internal: dict[str, list[dict]] = defaultdict(list)
    for row in base_manifest:
        if row["split"] == "train":
            train_by_internal[row["cow_id"]].append(row)
    rng = random.Random(cfg.seed + 7000 + k)
    result = []
    for physical in sorted(groups):
        reps = sorted(groups[physical], key=lambda r: int(r["rank"]))
        selected = reps[:min(k, 3)]
        for rank, row in enumerate(selected, 1):
            result.append({
                "cow_id": physical, "model_class_index": int(row["model_class_index"]),
                "memory_type": "old_representative", "image_path": row["image_path"], "rank": rank,
            })
        if k > 3:
            internal = reps[0]["model_internal_cow_id"]
            excluded_names = {Path(r["image_path"]).name for r in reps}
            candidates = [r for r in train_by_internal[internal] if Path(r["crop_image"]).name not in excluded_names]
            extra = rng.sample(candidates, k - 3)
            for offset, row in enumerate(extra, 4):
                result.append({
                    "cow_id": physical, "model_class_index": int(reps[0]["model_class_index"]),
                    "memory_type": "old_train_supplement", "image_path": row["crop_image"], "rank": offset,
                })
    return result
