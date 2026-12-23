"""Test five chunk sizes at 1,500 total optimizer updates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("HANWOO_SOURCE_DIR", str(HERE.parents[2] / "data-preparation" / "detection-and-crops"))).resolve()
PROJECT = HERE.parents[2]
COMMON_DIR = PROJECT / "models" / "embedding-and-losses"
sys.path.insert(0, str(COMMON_DIR))
sys.path.insert(0, str(HERE.parent))

from common import (  # noqa: E402
    ArcFaceHead,
    BalancedClassBatchSampler,
    EmbeddingNet,
    TypedLabeledDataset,
    build_cosine_scheduler,
    build_loader_for_samples,
    build_proto_bank_from_samples,
    build_transforms,
    checkpoint_payload,
    clone_frozen_teacher,
    distillation_kl,
    expand_arcface_head,
    extract_embeddings,
    feature_distillation_loss,
    prototype_pull_loss,
    safe_torch_load,
    safe_torch_save,
    seed_everything,
    supcon_loss,
)


from anchor_exclusion import batch_leave_one_out_proto_loss, build_leave_one_out_bank, leave_one_out_proto_loss
from shared.io import (read_csv, write_csv, write_json, images, sha256, append_log, run_key, paths_for, ensure_layout, git_commit, collect_rows)
from shared.gallery import (base_gallery, base_memory_rows)
from shared.evaluation import (evaluate, continual_metrics)
from shared.training import (optimizer_and_scheduler)
from shared.audit import AuditInputs, audit as shared_audit
from shared.summary import summarize as shared_summarize

DATA_ROOT = Path(os.environ.get("HANWOO_DATA_VIEW", str(PROJECT / "private-data" / "data-view"))).resolve()
BASE_DIR = Path(os.environ.get("LOO_BASE_DIR", str(PROJECT / "outputs" / "corrected_initial_comparison" / "full_batch_single"))).resolve()
BASE_CKPT = BASE_DIR / "best.pt"
BASE_CONFIG = BASE_DIR / "config.json"
BASE_MANIFEST = SOURCE / "manifests" / "identification_crop_manifest.csv"
CROSSWALK_DIR = SOURCE / "representative_view_crosswalk_gate"
OLD_REP_CSV = CROSSWALK_DIR / "base_memory_representative3_crosswalk.csv"
NEW_REP_CSV = CROSSWALK_DIR / "representative3_crosswalk.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEEDS = (101, 202, 303, 404)
LOSS_ARMS = {
    "arcface": (0.0, 0.0),
    "arcface_supcon": (0.02, 0.0),
    "arcface_proto": (0.0, 0.10),
    "full": (0.02, 0.10),
}
TASK_IDS = [[f"cow_{i:04d}" for i in range(start, start + 4)] for start in range(41, 73, 4)]
ORDER_CONFIGS = Path(os.environ.get("HANWOO_ORDER_CONFIGS", str(PROJECT / "configs" / "registration-orders"))).resolve()


def configure_tasks(cfg: "Config") -> None:
    """Use the identity order specified for each manuscript experiment."""
    global TASK_IDS
    if cfg.experiment.startswith("controlled_group_matched_s"):
        chunk = int(cfg.experiment.split("_s")[-1])
        if chunk not in {2, 4, 8, 16, 32}:
            raise ValueError(f"Unsupported chunk size: {chunk}")
        order = [f"cow_{i:04d}" for i in range(41, 73)]
    elif cfg.experiment.startswith("registration_order_o"):
        chunk = 4
        source = ORDER_CONFIGS / f"{cfg.experiment}__representative3__replay__m3__seed101.json"
        order = json.loads(source.read_text(encoding="utf-8"))["new_id_order"]
    else:
        raise ValueError(f"Unsupported sensitivity experiment: {cfg.experiment}")
    if len(order) != 32 or set(order) != {f"cow_{i:04d}" for i in range(41, 73)}:
        raise ValueError("Task order must contain each new ID exactly once")
    TASK_IDS = [order[i:i + chunk] for i in range(0, 32, chunk)]
    cfg.chunk_size = chunk
    cfg.sessions = len(TASK_IDS)


def matched_budgets(chunk: int) -> list[int]:
    """Match the original 1,500-update allocation by largest remainder."""
    def original(size):
        return [math.ceil(3 * (40 + size * session) / 24) * 25
                for session in range(1, 32 // size + 1)]
    source = original(chunk)
    total = sum(original(4))
    quotas = [total * value / sum(source) for value in source]
    allocation = [max(1, math.floor(value)) for value in quotas]
    remaining = total - sum(allocation)
    order = sorted(range(len(quotas)),
                   key=lambda index: (quotas[index] - math.floor(quotas[index]), index),
                   reverse=True)
    for index in order[:remaining]:
        allocation[index] += 1
    if sum(allocation) != 1500:
        raise RuntimeError("Matched chunk-size budget must total 1,500 updates")
    return allocation


@dataclass
class Config:
    experiment: str
    method: str
    registration: str
    seed: int
    base_memory_per_id: int = 3
    loss_arm: str = "full"
    base_checkpoint: str = str(BASE_CKPT)
    img_size: int = 192
    emb_dim: int = 256
    sessions: int = 8
    chunk_size: int = 4
    registration_shot: int = 3
    new_memory_per_id: int = 3
    inc_epochs: int = 25
    warmup_epochs: int = 1
    lr_backbone: float = 8e-5
    lr_head: float = 3e-4
    weight_decay: float = 1e-4
    min_lr_scale: float = 0.10
    grad_clip_norm: float = 5.0
    batch_p: int = 12
    batch_k: int = 2
    eval_batch_size: int = 128
    num_workers: int = 0
    arc_s: float = 30.0
    arc_m: float = 0.35
    ce_label_smoothing: float = 0.05
    supcon_lambda: float = 0.02
    supcon_temp: float = 0.07
    proto_lambda: float = 0.10
    proto_source: str = "batch_leave_one_out"
    distill_lambda: float = 1.0
    feat_distill_lambda: float = 0.20
    distill_temp: float = 2.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_policy: str = "fixed epoch 25; no test-based epoch selection"
    evaluation_policy: str = "RQ/incremental_test once after every session"
























def audit(root: Path, loss_arm: str = "full") -> None:
    shared_audit(root, loss_arm, inputs=AuditInputs(
        data_root=DATA_ROOT, base_ckpt=BASE_CKPT, base_config=BASE_CONFIG,
        old_rep_csv=OLD_REP_CSV, new_rep_csv=NEW_REP_CSV,
        loss_arms=LOSS_ARMS, task_ids=TASK_IDS,
    ))


def load_context(cfg: Config):
    checkpoint = safe_torch_load(BASE_CKPT, map_location=cfg.device)
    base_cfg = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    if bool(base_cfg.get("supcon_lambda", 0)) != bool(cfg.supcon_lambda) or \
       bool(base_cfg.get("proto_lambda", 0)) != bool(cfg.proto_lambda):
        raise ValueError(f"Initial and incremental loss arms differ: {BASE_DIR} vs {cfg.loss_arm}")
    if cfg.proto_lambda and (cfg.proto_source != "batch_leave_one_out" or
                             base_cfg.get("proto_source") != "batch_leave_one_out"):
        raise ValueError("Initial and incremental prototype targets must both be within-batch leave-one-out")
    base_cow2idx = checkpoint["train_cow2idx"]
    all_cow2idx = dict(base_cow2idx)
    for cow in [cow for task in TASK_IDS for cow in task]:
        all_cow2idx[cow] = len(all_cow2idx)
    idx2cow = {idx: cow for cow, idx in all_cow2idx.items()}
    old_rows = read_csv(OLD_REP_CSV)
    physical_by_index = {int(r["model_class_index"]): r["physical_cow_id"] for r in old_rows}
    idx2cow.update(physical_by_index)
    return checkpoint, base_cow2idx, all_cow2idx, idx2cow, old_rows


def registration_rows(cfg: Config, out_path: Path) -> list[dict]:
    if out_path.is_file():
        return read_csv(out_path)
    session_by_cow = {cow: session for session, ids in enumerate(TASK_IDS, 1) for cow in ids}
    if cfg.registration == "representative3":
        rows = read_csv(NEW_REP_CSV)
        result = [{
            "experiment": cfg.experiment, "seed": cfg.seed,
            "session": session_by_cow[r["cow_id"]],
            "cow_id": r["cow_id"], "selection_method": "Representative-3",
            "view_label_if_available": "representative", "image_path": r["image_path"],
            "rank": int(r["rank"]),
        } for r in rows]
    elif cfg.registration == "random3":
        rng = random.Random(cfg.seed)
        result = []
        for number in range(41, 73):
            cow = f"cow_{number:04d}"
            chosen = rng.sample(images(DATA_ROOT / "incremental_pool" / cow), 3)
            for rank, path in enumerate(chosen, 1):
                result.append({
                    "experiment": cfg.experiment, "seed": cfg.seed,
                    "session": session_by_cow[cow], "cow_id": cow,
                    "selection_method": "Random-3", "view_label_if_available": "",
                    "image_path": str(path.resolve()), "rank": rank,
                })
    else:
        raise ValueError(cfg.registration)
    write_csv(out_path, result)
    return result








def _train_one_session_epochs(
    cfg: Config,
    model: EmbeddingNet,
    head: ArcFaceHead,
    teacher_model: EmbeddingNet,
    teacher_head: ArcFaceHead,
    samples,
    train_transform,
    eval_transform,
    session: int,
    history_path: Path,
    log_path: Path,
) -> list[dict]:
    """Train one task using the original epoch-based update loop."""
    dataset = TypedLabeledDataset(samples, transform=train_transform)
    sampler = BalancedClassBatchSampler(dataset, cfg.batch_p, cfg.batch_k, seed=cfg.seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"))
    optimizer, scheduler = optimizer_and_scheduler(cfg, model, head)
    teacher_classes = teacher_head.weight.shape[0]
    history = []
    use_memory_ce = cfg.method in {"replay", "cumulative_joint"}
    use_distillation = cfg.method == "distillation"
    for epoch in range(1, cfg.inc_epochs + 1):
        loo_bank = build_leave_one_out_bank(
            model, samples, eval_transform, head.weight.shape[0], cfg.eval_batch_size, cfg.num_workers, cfg.device
        ) if cfg.proto_lambda and cfg.proto_source == "full_train_bank" else None
        model.train()
        head.train()
        totals = defaultdict(float)
        total_count = 0
        for batch_images, labels, paths, sample_types in loader:
            if cfg.method in {"new_only", "distillation"}:
                if len(paths) != 12 or len(set(paths)) != 12:
                    raise ValueError("New-only/Distillation batch must contain 12 unique source images")
                unique_labels, class_counts = torch.unique(labels, return_counts=True)
                if len(unique_labels) != 4 or not bool(torch.all(class_counts == 3)):
                    raise ValueError("New-only/Distillation batch must contain four IDs with three images each")
            batch_images = batch_images.to(cfg.device, non_blocking=True)
            labels = labels.to(cfg.device, non_blocking=True)
            current_mask = torch.tensor([x == "current" for x in sample_types], dtype=torch.bool, device=cfg.device)
            memory_mask = ~current_mask
            embeddings = model(batch_images)
            logits = head(embeddings, labels)
            zero = torch.tensor(0.0, device=cfg.device)
            ce_current = F.cross_entropy(
                logits[current_mask], labels[current_mask], label_smoothing=cfg.ce_label_smoothing
            ) if current_mask.any() else zero
            ce_memory = F.cross_entropy(
                logits[memory_mask], labels[memory_mask], label_smoothing=cfg.ce_label_smoothing
            ) if use_memory_ce and memory_mask.any() else zero
            loss_supcon = supcon_loss(embeddings, labels, cfg.supcon_temp) if cfg.supcon_lambda else zero
            loss_proto = (batch_leave_one_out_proto_loss(embeddings, labels)
                          if cfg.proto_lambda and cfg.proto_source == "batch_leave_one_out"
                          else leave_one_out_proto_loss(embeddings, labels, paths, loo_bank)
                          if cfg.proto_lambda else zero)
            loss_distill = zero
            loss_feature = zero
            if use_distillation:
                with torch.no_grad():
                    teacher_embeddings = teacher_model(batch_images)
                    teacher_logits = teacher_head.forward_logits_no_margin(teacher_embeddings)
                student_logits = head.forward_logits_no_margin(embeddings)[:, :teacher_classes]
                loss_distill = distillation_kl(student_logits, teacher_logits, cfg.distill_temp)
                loss_feature = feature_distillation_loss(embeddings, teacher_embeddings)
            loss = (
                ce_current + ce_memory + cfg.supcon_lambda * loss_supcon + cfg.proto_lambda * loss_proto
                + cfg.distill_lambda * loss_distill + cfg.feat_distill_lambda * loss_feature
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), cfg.grad_clip_norm)
            optimizer.step()
            count = batch_images.size(0)
            for name, value in {
                "train_loss": loss, "ce_current": ce_current, "ce_memory": ce_memory,
                "supcon": loss_supcon, "prototype": loss_proto,
                "distill_logit": loss_distill, "distill_feature": loss_feature,
            }.items():
                totals[name] += float(value.item()) * count
            total_count += count
        scheduler.step()
        row = {"epoch": epoch, "lr_backbone": optimizer.param_groups[0]["lr"]}
        row.update({name: value / total_count for name, value in totals.items()})
        history.append(row)
        append_log(log_path, f"S{session:02d} VE{epoch:03d}/{cfg.inc_epochs} loss={row['train_loss']:.6f}")
    write_csv(history_path, history)
    return history


_standard_train_one_session = _train_one_session_epochs
_StandardSampler = BalancedClassBatchSampler


def train_one_session(cfg, model, head, teacher_model, teacher_head, samples,
                      train_transform, eval_transform, session, history_path, log_path):
    """Cap the epoch loop at the assigned number of optimizer updates."""
    budget = matched_budgets(cfg.chunk_size)[session - 1]
    pilot_updates = int(os.environ.get("LOO_MATCHED_PILOT_UPDATES", "0"))
    if pilot_updates:
        budget = min(budget, pilot_updates)
    nominal_steps = math.ceil(len(samples) / (cfg.batch_p * cfg.batch_k))
    cfg.inc_epochs = math.ceil(budget / nominal_steps)
    created = []

    class BudgetSampler(_StandardSampler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.remaining = budget
            self.steps_taken = []
            created.append(self)

        def __iter__(self):
            steps = min(self.steps_per_epoch, self.remaining)
            iterator = super().__iter__()
            for _ in range(steps):
                batch = next(iterator)
                if len(batch) != len(set(batch)):
                    raise ValueError("Matched chunk batch repeats a source image")
                yield batch
            self.remaining -= steps
            self.steps_taken.append(steps)

    global BalancedClassBatchSampler
    BalancedClassBatchSampler = BudgetSampler
    try:
        history = _standard_train_one_session(
            cfg, model, head, teacher_model, teacher_head, samples,
            train_transform, eval_transform, session, history_path, log_path,
        )
    finally:
        BalancedClassBatchSampler = _StandardSampler
    sampler = created[0]
    if sampler.remaining != 0 or sum(sampler.steps_taken) != budget or len(history) != cfg.inc_epochs:
        raise RuntimeError("Matched chunk update budget was not met")
    cumulative = 0
    for row, steps in zip(history, sampler.steps_taken):
        cumulative += steps
        row.update({"optimizer_updates": steps, "cumulative_optimizer_updates": cumulative,
                    "image_exposure_slots": 24 * steps})
    write_csv(history_path, history)
    return history






def load_task_matrix(path: Path) -> list[list[float | None]]:
    if not path.is_file():
        return []
    rows = read_csv(path)
    size = 1 + max(int(r["after_session"]) for r in rows)
    matrix = [[None] * (1 + len(TASK_IDS)) for _ in range(size)]
    for row in rows:
        matrix[int(row["after_session"])][int(row["task_index"])] = float(row["accuracy"])
    return matrix


def save_task_matrix(path: Path, matrix: list[list[float | None]], cfg: Config) -> None:
    rows = []
    labels = ["Old_1_40"] + [f"S{i}_{'_'.join(ids)}" for i, ids in enumerate(TASK_IDS, 1)]
    for after, values in enumerate(matrix):
        for task, value in enumerate(values):
            if value is not None:
                rows.append({
                    "experiment": cfg.experiment, "method": cfg.method, "registration": cfg.registration,
                    "seed": cfg.seed, "after_session": after, "evaluated_task": labels[task],
                    "task_index": task, "accuracy": value,
                })
    write_csv(path, rows)


def run_experiment(root: Path, cfg: Config) -> None:
    """Execute one chunk size with 1,500 total optimizer updates."""
    configure_tasks(cfg)
    cfg.checkpoint_policy = "fixed 1,500 total optimizer updates; proportional per-task allocation"
    if cfg.method in {"new_only", "distillation"}:
        cfg.batch_p, cfg.batch_k = 4, 3
    key = run_key(cfg)
    out = paths_for(root, key)
    if (out["metrics"] / "final_metrics.json").is_file():
        print(f"[SKIP COMPLETE] {key}", flush=True)
        return
    for name in ("log_dir", "ckpt", "manifest", "metrics"):
        out[name].mkdir(parents=True, exist_ok=True)
    cfg_payload = asdict(cfg) | {
        "run_key": key, "created_at": datetime.now().isoformat(), "command_line": " ".join(sys.argv),
        "git_commit": git_commit(), "data_root": str(DATA_ROOT),
        "train_source": str(DATA_ROOT / "train"), "test_source_old": str(DATA_ROOT / "test"),
        "test_source_new": str(DATA_ROOT / "incremental_test"),
        "new_id_order": [cow for task in TASK_IDS for cow in task],
        "task_ids": TASK_IDS,
        "matched_update_budgets": matched_budgets(cfg.chunk_size),
        "matched_total_updates": 1500,
        "pilot_updates": int(os.environ.get("LOO_MATCHED_PILOT_UPDATES", "0")),
    }
    write_json(out["config"], cfg_payload)
    append_log(out["log"], json.dumps(cfg_payload, ensure_ascii=False))
    seed_everything(cfg.seed)
    checkpoint, base_cow2idx, all_cow2idx, idx2cow, old_rep_rows = load_context(cfg)
    base_manifest = read_csv(BASE_MANIFEST, "utf-8")
    registration = registration_rows(cfg, out["manifest"] / "registration_manifest.csv")
    selected_by_cow: dict[str, list[dict]] = defaultdict(list)
    for row in registration:
        selected_by_cow[row["cow_id"]].append(row)
    old_gallery = base_gallery(old_rep_rows)
    base_mem_rows = base_memory_rows(cfg, old_rep_rows, base_manifest)
    write_csv(out["manifest"] / "base_memory_manifest.csv", base_mem_rows)
    base_memory = [(r["image_path"], int(r["model_class_index"]), "memory") for r in base_mem_rows]
    all_old_train = [
        (r["crop_image"], base_cow2idx[r["cow_id"]], "memory")
        for r in base_manifest if r["split"] == "train"
    ]
    old_queries = [
        (r["crop_image"], base_cow2idx[r["cow_id"]], "old_rq_query")
        for r in base_manifest if r["split"] == "test"
    ]
    new_query = {
        cow: [(str(p.resolve()), all_cow2idx[cow], "new_rq_query") for p in images(DATA_ROOT / "incremental_test" / cow)]
        for cow in [f"cow_{i:04d}" for i in range(41, 73)]
    }
    train_transform = build_transforms(cfg.img_size, train=True)
    eval_transform = build_transforms(cfg.img_size, train=False)
    model = EmbeddingNet(cfg.emb_dim, pretrained=False).to(cfg.device)
    head = ArcFaceHead(cfg.emb_dim, 40, cfg.arc_s, cfg.arc_m).to(cfg.device)

    completed = 0
    for session in range(1, cfg.sessions + 1):
        if (out["ckpt"] / f"session_{session:02d}.pt").is_file() and (out["metrics"] / f"session_{session:02d}.json").is_file():
            completed = session
        else:
            break
    if completed:
        state = safe_torch_load(out["ckpt"] / f"session_{completed:02d}.pt", map_location=cfg.device)
        model.load_state_dict(state["model_state"])
        head = ArcFaceHead(cfg.emb_dim, 40 + sum(len(ids) for ids in TASK_IDS[:completed]), cfg.arc_s, cfg.arc_m).to(cfg.device)
        head.load_state_dict(state["head_state"])
    else:
        model.load_state_dict(checkpoint["model_state"])
        head.load_state_dict(checkpoint["head_state"])

    session_rows = [json.loads((out["metrics"] / f"session_{s:02d}.json").read_text(encoding="utf-8")) for s in range(1, completed + 1)]
    task_matrix_path = out["metrics"] / "task_matrix_long.csv"
    task_matrix = load_task_matrix(task_matrix_path)
    if not task_matrix:
        base_metrics, base_tasks, _, _, _, _ = evaluate(
            cfg, model if completed == 0 else EmbeddingNet(cfg.emb_dim, pretrained=False).to(cfg.device),
            old_gallery, old_queries, eval_transform, set(), set(), [set(range(40))], idx2cow,
            out["metrics"] / "base_per_id_metrics.csv",
        ) if completed == 0 else ({}, [], 0, 0, 0, 0)
        if completed == 0:
            task_matrix = [base_tasks + [None] * cfg.sessions]
            write_json(out["metrics"] / "base_reference.json", base_metrics)
            save_task_matrix(task_matrix_path, task_matrix, cfg)
        else:
            raise RuntimeError(f"Missing task matrix for resumed run {key}")
    base_old_acc = task_matrix[0][0]

    seen_ids = [cow for task in TASK_IDS[:completed] for cow in task]
    seen_gallery = [
        (row["image_path"], all_cow2idx[row["cow_id"]], "gallery")
        for cow in seen_ids for row in selected_by_cow[cow]
    ]
    previous_new_memory = [
        (row["image_path"], all_cow2idx[row["cow_id"]], "memory")
        for cow in seen_ids for row in selected_by_cow[cow]
    ]
    memory_manifest = []
    for row in base_mem_rows:
        memory_manifest.append({
            "experiment": cfg.experiment, "seed": cfg.seed, "session": 0, "cow_id": row["cow_id"],
            "memory_type": row["memory_type"], "image_path": row["image_path"],
            "file_bytes": Path(row["image_path"]).stat().st_size,
        })
    for s, ids in enumerate(TASK_IDS[:completed], 1):
        for cow in ids:
            for row in selected_by_cow[cow]:
                memory_manifest.append({
                    "experiment": cfg.experiment, "seed": cfg.seed, "session": s, "cow_id": cow,
                    "memory_type": "previous_new_registration", "image_path": row["image_path"],
                    "file_bytes": Path(row["image_path"]).stat().st_size,
                })

    for session in range(completed + 1, cfg.sessions + 1):
        session_start = time.perf_counter()
        if cfg.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        current_ids = TASK_IDS[session - 1]
        prep_start = time.perf_counter()
        current_rows = [row for cow in current_ids for row in selected_by_cow[cow]]
        current_samples = [(r["image_path"], all_cow2idx[r["cow_id"]], "current") for r in current_rows]
        if cfg.method == "replay":
            train_samples = list(base_memory) + list(previous_new_memory) + current_samples
        elif cfg.method == "new_only" or cfg.method == "distillation":
            train_samples = current_samples
        elif cfg.method == "cumulative_joint":
            train_samples = list(all_old_train) + list(previous_new_memory) + current_samples
        elif cfg.method == "frozen_prototype":
            train_samples = []
        else:
            raise ValueError(cfg.method)
        prep_time = time.perf_counter() - prep_start

        expansion_start = time.perf_counter()
        teacher_model, teacher_head = clone_frozen_teacher(model, head, cfg.device)
        torch.manual_seed(cfg.seed * 1000 + session)
        if cfg.device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg.seed * 1000 + session)
        head = expand_arcface_head(head, head.weight.shape[0] + len(current_ids)).to(cfg.device)
        expansion_time = time.perf_counter() - expansion_start

        train_start = time.perf_counter()
        if cfg.method == "frozen_prototype":
            history = []
            write_csv(out["log_dir"] / f"session_{session:02d}_history.csv", [])
        else:
            history = train_one_session(
                cfg, model, head, teacher_model, teacher_head, train_samples,
                train_transform, eval_transform, session,
                out["log_dir"] / f"session_{session:02d}_history.csv", out["log"],
            )
        train_time = time.perf_counter() - train_start
        del teacher_model, teacher_head

        seen_ids.extend(current_ids)
        for row in current_rows:
            seen_gallery.append((row["image_path"], all_cow2idx[row["cow_id"]], "gallery"))
            previous_new_memory.append((row["image_path"], all_cow2idx[row["cow_id"]], "memory"))
            memory_manifest.append({
                "experiment": cfg.experiment, "seed": cfg.seed, "session": session,
                "cow_id": row["cow_id"], "memory_type": "previous_new_registration",
                "image_path": row["image_path"], "file_bytes": Path(row["image_path"]).stat().st_size,
            })
        query = list(old_queries)
        for cow in seen_ids:
            query.extend(new_query[cow])
        gallery = list(old_gallery) + list(seen_gallery)
        current_labels = {all_cow2idx[cow] for cow in current_ids}
        seen_new_labels = {all_cow2idx[cow] for cow in seen_ids}
        task_sets = [set(range(40))] + [
            {all_cow2idx[cow] for cow in ids} for ids in TASK_IDS[:session]
        ]
        metrics, task_acc, gallery_time, eval_time, gallery_count, gallery_bytes = evaluate(
            cfg, model, gallery, query, eval_transform, current_labels, seen_new_labels, task_sets, idx2cow,
            out["metrics"] / f"session_{session:02d}_per_id.csv",
        )
        matrix_row = task_acc + [None] * (1 + cfg.sessions - len(task_acc))
        task_matrix.append(matrix_row)
        bwt, forgetting = continual_metrics(task_matrix, session)
        replay_samples = (
            len(base_memory) + len(previous_new_memory) - len(current_samples)
            if cfg.method == "replay" else (len(all_old_train) + len(previous_new_memory) - len(current_samples) if cfg.method == "cumulative_joint" else 0)
        )
        replay_paths = [p for p, _, _ in (base_memory + previous_new_memory[:-len(current_samples)])] if cfg.method == "replay" else (
            [p for p, _, _ in (all_old_train + previous_new_memory[:-len(current_samples)])] if cfg.method == "cumulative_joint" else []
        )
        memory_bytes = sum(Path(p).stat().st_size for p in replay_paths)
        peak_allocated = torch.cuda.max_memory_allocated() / 1024**2 if cfg.device.startswith("cuda") else 0.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**2 if cfg.device.startswith("cuda") else 0.0
        session_total = time.perf_counter() - session_start
        row = {
            "experiment": cfg.experiment, "method": cfg.method, "registration": cfg.registration,
            "seed": cfg.seed, "session": session, "new_ids": ",".join(current_ids),
            "optimizer_updates": sum(r["optimizer_updates"] for r in history),
            "image_exposure_slots": sum(r["image_exposure_slots"] for r in history),
            "num_registered_old": 40,
            "num_registered_new": sum(len(ids) for ids in TASK_IDS[:session]),
            "num_total_ids": 40 + sum(len(ids) for ids in TASK_IDS[:session]),
            **metrics,
            "AIA": float(np.mean([r["all_acc"] for r in session_rows] + [metrics["all_acc"]])),
            "BWT": bwt, "forgetting": forgetting, "old_change_from_base": metrics["old_acc"] - base_old_acc,
            "data_preparation_time_sec": prep_time, "head_expansion_time_sec": expansion_time,
            "train_time_sec": train_time, "gallery_time_sec": gallery_time, "eval_time_sec": eval_time,
            "session_time_sec": session_total, "peak_gpu_allocated_mb": peak_allocated,
            "peak_gpu_reserved_mb": peak_reserved, "memory_images": replay_samples,
            "memory_bytes": memory_bytes, "gallery_embedding_count": gallery_count,
            "gallery_embedding_bytes": gallery_bytes,
        }
        session_rows.append(row)
        write_json(out["metrics"] / f"session_{session:02d}.json", row)
        write_csv(out["metrics"] / "session_metrics.csv", session_rows)
        save_task_matrix(task_matrix_path, task_matrix, cfg)
        write_csv(out["manifest"] / "memory_manifest.csv", memory_manifest)
        payload = checkpoint_payload(cfg, model, head, extra={
            "session": session, "seen_new_ids": seen_ids, "all_cow2idx": all_cow2idx,
            "registration_manifest": registration,
        })
        ckpt_path = out["ckpt"] / f"session_{session:02d}.pt"
        safe_torch_save(payload, ckpt_path)
        row["checkpoint_bytes"] = ckpt_path.stat().st_size
        write_json(out["metrics"] / f"session_{session:02d}.json", row)
        write_csv(out["metrics"] / "session_metrics.csv", session_rows)
        print(
            f"[{key}] S{session}/{cfg.sessions} old={row['old_acc']:.2f} new={row['cumulative_new_acc']:.2f} "
            f"all={row['all_acc']:.2f} time={session_total:.1f}s",
            flush=True,
        )
        if os.environ.get("LOO_PILOT_ONE_SESSION") == "1":
            return

    final = dict(session_rows[-1])
    final.update({
        "run_key": key, "total_time_sec": sum(r["session_time_sec"] for r in session_rows),
        "mean_session_time_sec": float(np.mean([r["session_time_sec"] for r in session_rows])),
        "peak_gpu_mb": max(r["peak_gpu_allocated_mb"] for r in session_rows),
        "base_memory_per_id": cfg.base_memory_per_id,
        "checkpoint": str(out["ckpt"] / f"session_{cfg.sessions:02d}.pt"),
    })
    write_json(out["metrics"] / "final_metrics.json", final)
    print(f"[RUN COMPLETE] {key}", flush=True)
    del model, head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plan() -> list[Config]:
    runs = []
    for seed in SEEDS:
        runs.append(Config("proposed", "replay", "representative3", seed, 3))
    for seed in SEEDS:
        runs.append(Config("registration_comparison", "replay", "random3", seed, 3))
    runs.append(Config("method_comparison", "frozen_prototype", "representative3", 0, 3))
    for method in ("new_only", "distillation", "cumulative_joint"):
        for seed in SEEDS:
            runs.append(Config("method_comparison", method, "representative3", seed, 3))
    for memory in (0, 1, 2, 5):
        for seed in SEEDS:
            runs.append(Config("memory_ablation", "replay", "representative3", seed, memory))
    return runs


def evaluate_nts(root: Path) -> None:
    rows = []
    per_id_rows = []
    query_rows = []
    for seed in SEEDS:
        cfg = Config("proposed", "replay", "representative3", seed, 3)
        key = run_key(cfg)
        out = paths_for(root, key)
        state = safe_torch_load(out["ckpt"] / "session_08.pt", map_location=cfg.device)
        checkpoint, _base_map, all_cow2idx, idx2cow, old_rep_rows = load_context(cfg)
        model = EmbeddingNet(cfg.emb_dim, pretrained=False).to(cfg.device)
        model.load_state_dict(state["model_state"])
        model.eval()
        registration = read_csv(out["manifest"] / "registration_manifest.csv")
        gallery = base_gallery(old_rep_rows) + [
            (r["image_path"], all_cow2idx[r["cow_id"]], "gallery") for r in registration
        ]
        queries = [
            (str(path.resolve()), all_cow2idx[f"cow_{i:04d}"], "nts_query")
            for i in range(41, 73) for path in images(DATA_ROOT / "corss-session robustness test" / f"cow_{i:04d}")
        ]
        transform = build_transforms(cfg.img_size, train=False)
        gloader = build_loader_for_samples(gallery, transform, cfg.eval_batch_size, cfg.num_workers)
        qloader = build_loader_for_samples(queries, transform, cfg.eval_batch_size, cfg.num_workers)
        gemb, glabels, _, _ = extract_embeddings(model, gloader, cfg.device)
        qemb, qlabels, qpaths, _ = extract_embeddings(model, qloader, cfg.device)
        classes = sorted(glabels.unique().tolist())
        protos = torch.stack([F.normalize(F.normalize(gemb[glabels == c], dim=1).mean(0), dim=0) for c in classes])
        pred = torch.tensor(classes)[(F.normalize(qemb, dim=1) @ protos.t()).argmax(1)]
        yt, yp = qlabels.numpy(), pred.numpy()
        for path, actual, predicted in zip(qpaths, yt, yp):
            query_rows.append({"seed": seed, "condition": "Additional test", "path": path,
                               "true_id": idx2cow[int(actual)], "predicted_id": idx2cow[int(predicted)]})
        rq_queries = [
            (str(path.resolve()), all_cow2idx[f"cow_{i:04d}"], "new_rq_query")
            for i in range(41, 73) for path in images(DATA_ROOT / "incremental_test" / f"cow_{i:04d}")
        ]
        rqloader = build_loader_for_samples(rq_queries, transform, cfg.eval_batch_size, cfg.num_workers)
        rqemb, rqlabels, rqpaths, _ = extract_embeddings(model, rqloader, cfg.device)
        rqpred = torch.tensor(classes)[(F.normalize(rqemb, dim=1) @ protos.t()).argmax(1)]
        for path, actual, predicted in zip(rqpaths, rqlabels.numpy(), rqpred.numpy()):
            query_rows.append({"seed": seed, "condition": "Test", "path": path,
                               "true_id": idx2cow[int(actual)], "predicted_id": idx2cow[int(predicted)]})
        correct = yt == yp
        new_labels = list(range(40, 72))
        new_acc = 100 * float(correct.mean())
        macro = 100 * float(f1_score(yt, yp, labels=new_labels, average="macro", zero_division=0))
        rq = json.loads((out["metrics"] / "final_metrics.json").read_text(encoding="utf-8"))
        rq_per_id = read_csv(out["metrics"] / "session_08_per_id.csv")
        rq_new_macro = float(np.mean([float(row["f1"]) for row in rq_per_id if row["group"] == "New"]))
        rows.extend([
            {"dataset": "RQ", "seed": seed, "new_acc": rq["cumulative_new_acc"], "new_macro_f1": rq_new_macro, "query_count": len(rq_queries)},
            {"dataset": "NTS", "seed": seed, "new_acc": new_acc, "new_macro_f1": macro, "query_count": len(yt)},
        ])
        for label in new_labels:
            mask = yt == label
            per_id_rows.append({
                "dataset": "NTS", "seed": seed, "cow_id": idx2cow[label],
                "accuracy": 100 * float(correct[mask].mean()), "num_test_images": int(mask.sum()),
                "correct": int(correct[mask].sum()), "incorrect": int(mask.sum() - correct[mask].sum()),
            })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(root / "06_metrics" / "time_of_day.csv", rows)
    write_csv(root / "06_metrics" / "nts_per_id_metrics.csv", per_id_rows)
    write_csv(root / "06_metrics" / "evening_query_predictions.csv", query_rows)
    print("[NTS COMPLETE]", flush=True)






def summarize(root: Path) -> None:
    shared_summarize(root, plan_fn=plan)


def run_all(root: Path) -> None:
    ensure_layout(root)
    if not (root / "01_audit" / "audit_report.json").is_file():
        audit(root)
    runs = plan()
    write_json(root / "02_configs" / "experiment_plan.json", [asdict(cfg) | {"run_key": run_key(cfg)} for cfg in runs])
    for index, cfg in enumerate(runs, 1):
        print(f"[PLAN {index}/{len(runs)}] {run_key(cfg)}", flush=True)
        run_experiment(root, cfg)
    evaluate_nts(root)
    summarize(root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["audit", "run", "all", "nts", "summarize"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--method")
    parser.add_argument("--registration")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--memory", type=int, default=3)
    parser.add_argument("--loss-arm", choices=tuple(LOSS_ARMS), default="full")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    ensure_layout(root)
    if args.command == "audit":
        audit(root, args.loss_arm)
    elif args.command == "all":
        run_all(root)
    elif args.command == "nts":
        evaluate_nts(root)
    elif args.command == "summarize":
        summarize(root)
    else:
        if None in (args.experiment, args.method, args.registration, args.seed):
            parser.error("run requires --experiment --method --registration --seed")
        cfg = Config(args.experiment, args.method, args.registration, args.seed, args.memory,
                     loss_arm=args.loss_arm)
        cfg.supcon_lambda, cfg.proto_lambda = LOSS_ARMS[args.loss_arm]
        if os.environ.get("LOO_PILOT_ONE_SESSION") == "1":
            cfg.inc_epochs = 1
        run_experiment(root, cfg)


if __name__ == "__main__":
    main()
