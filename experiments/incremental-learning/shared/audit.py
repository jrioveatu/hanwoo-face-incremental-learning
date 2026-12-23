"""Validate dataset isolation, registration mappings, and initial checkpoint settings."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from common import safe_torch_load
from shared.io import ensure_layout, git_commit, images, read_csv, sha256, write_csv, write_json


@dataclass(frozen=True)
class AuditInputs:
    data_root: Path
    base_ckpt: Path
    base_config: Path
    old_rep_csv: Path
    new_rep_csv: Path
    loss_arms: dict
    task_ids: list[list[str]]


def audit(root: Path, loss_arm: str = "full", *, inputs: AuditInputs) -> None:
    """Check input counts, crosswalk integrity, and forbidden data leakage."""
    DATA_ROOT = inputs.data_root
    BASE_CKPT = inputs.base_ckpt
    BASE_CONFIG = inputs.base_config
    OLD_REP_CSV = inputs.old_rep_csv
    NEW_REP_CSV = inputs.new_rep_csv
    LOSS_ARMS = inputs.loss_arms
    TASK_IDS = inputs.task_ids
    ensure_layout(root)
    audit_dir = root / "01_audit"
    split_names = [
        "train", "val", "test", "incremental_pool", "incremental_test",
        "representative_view", "corss-session robustness test",
    ]
    split_rows = []
    file_rows = []
    for split in split_names:
        split_root = DATA_ROOT / split
        dirs = sorted(p for p in split_root.iterdir() if p.is_dir())
        counts = [len(images(p)) for p in dirs]
        split_rows.append({
            "dataset": split,
            "id_count": len(dirs),
            "image_count": sum(counts),
            "min_images_per_id": min(counts),
            "max_images_per_id": max(counts),
            "first_id": dirs[0].name,
            "last_id": dirs[-1].name,
        })
        for path in images(split_root):
            file_rows.append({"dataset": split, "image_path": str(path.resolve()), "sha256": sha256(path)})
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in file_rows:
        by_hash[row["sha256"]].append(row)
    duplicate_rows = []
    forbidden = []
    evaluation = {"test", "incremental_test", "corss-session robustness test"}
    development = {"train", "val", "incremental_pool", "representative_view"}
    for digest, group in by_hash.items():
        if len(group) < 2:
            continue
        splits = sorted({r["dataset"] for r in group})
        row = {
            "sha256": digest,
            "copies": len(group),
            "datasets": ";".join(splits),
            "paths": ";".join(r["image_path"] for r in group),
        }
        duplicate_rows.append(row)
        if evaluation.intersection(splits) and development.intersection(splits):
            forbidden.append(row)

    old_rows = read_csv(OLD_REP_CSV)
    new_rows = read_csv(NEW_REP_CSV)
    old_groups: dict[str, list[dict]] = defaultdict(list)
    new_groups: dict[str, list[dict]] = defaultdict(list)
    for row in old_rows:
        old_groups[row["physical_cow_id"]].append(row)
    for row in new_rows:
        new_groups[row["cow_id"]].append(row)
    crosswalk_ok = (
        len(old_rows) == 120
        and len(old_groups) == 40
        and all(len(v) == 3 for v in old_groups.values())
        and {int(r["model_class_index"]) for r in old_rows} == set(range(40))
        and len(new_rows) == 96
        and len(new_groups) == 32
        and all(len(v) == 3 for v in new_groups.values())
        and all(Path(r["image_path"]).is_file() for r in old_rows + new_rows)
    )
    checkpoint = safe_torch_load(BASE_CKPT, map_location="cpu")
    checkpoint_map = checkpoint["train_cow2idx"]
    base_cfg = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    incremental_supcon, incremental_proto = LOSS_ARMS[loss_arm]
    base_loss_matches = (
        bool(base_cfg.get("supcon_lambda", 0)) == bool(incremental_supcon)
        and bool(base_cfg.get("proto_lambda", 0)) == bool(incremental_proto)
        and (not incremental_proto or base_cfg.get("proto_source") == "batch_leave_one_out")
    )
    report = {
        "created_at": datetime.now().isoformat(),
        "data_root": str(DATA_ROOT),
        "dataset_summary": split_rows,
        "duplicate_hash_groups": len(duplicate_rows),
        "forbidden_development_evaluation_hash_overlap_count": len(forbidden),
        "expected_source_copy_groups": {
            "representative_view_train": sum("representative_view;train" == r["datasets"] for r in duplicate_rows),
            "incremental_pool_representative_view": sum("incremental_pool;representative_view" == r["datasets"] for r in duplicate_rows),
        },
        "crosswalk_ok": crosswalk_ok,
        "crosswalk_source": str(OLD_REP_CSV),
        "checkpoint": str(BASE_CKPT),
        "checkpoint_sha256": sha256(BASE_CKPT),
        "checkpoint_bytes": BASE_CKPT.stat().st_size,
        "checkpoint_class_count": len(checkpoint_map),
        "loss_arm": loss_arm,
        "incremental_proto_source": "batch_leave_one_out",
        "base_loss_matches_incremental_arm": base_loss_matches,
        "input_size": base_cfg["img_size"],
        "embedding_dimension": base_cfg["emb_dim"],
        "l2_normalized_embedding": base_cfg["l2_normalized_embedding"],
        "incremental_loss": {
            "arcface_s": 30.0, "arcface_m": 0.35, "label_smoothing": 0.05,
            "supervised_contrastive_lambda": incremental_supcon, "supervised_contrastive_temperature": 0.07,
            "prototype_lambda": incremental_proto,
        },
        "sessions": {str(i + 1): ids for i, ids in enumerate(TASK_IDS)},
        "metric_definitions": {
            "AIA": "mean All accuracy over sessions 1..8",
            "BWT": "mean(final task accuracy - task accuracy when learned) over old/task1..task7",
            "Forgetting": "mean(max prior task accuracy - final task accuracy) over old/task1..task7",
        },
        "git_commit": git_commit(),
        "audit_passed": len(forbidden) == 0 and crosswalk_ok and BASE_CKPT.is_file() and base_loss_matches,
    }
    write_csv(audit_dir / "dataset_summary.csv", split_rows)
    write_csv(audit_dir / "duplicate_hash_groups.csv", duplicate_rows)
    write_csv(audit_dir / "forbidden_leakage.csv", forbidden, ["sha256", "copies", "datasets", "paths"])
    write_csv(audit_dir / "physical_to_internal_crosswalk.csv", old_rows)
    write_json(audit_dir / "audit_report.json", report)
    if not report["audit_passed"]:
        raise RuntimeError(f"Audit gate failed: {report}")
    print(f"[AUDIT PASS] datasets={len(split_rows)} forbidden_leakage=0 crosswalk=pass", flush=True)
