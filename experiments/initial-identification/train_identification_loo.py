from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("HANWOO_SOURCE_DIR", str(ROOT.parents[1] / "data-preparation" / "detection-and-crops"))).resolve()
COMMON_DIR = ROOT.parents[1] / "models" / "embedding-and-losses"
sys.path.insert(0, str(COMMON_DIR))

from common import (  # noqa: E402
    ArcFaceHead,
    BalancedClassBatchSampler,
    EmbeddingNet,
    build_cosine_scheduler,
    build_proto_bank_from_samples,
    build_transforms,
    checkpoint_payload,
    extract_embeddings,
    prototype_pull_loss,
    safe_torch_load,
    safe_torch_save,
    seed_everything,
    supcon_loss,
)


from anchor_exclusion import (
    batch_leave_one_out_proto_loss, build_leave_one_out_bank, leave_one_out_proto_loss,
)

MANIFEST = SOURCE / "manifests" / "identification_crop_manifest.csv"
OUTPUT = Path(os.environ.get("LOO_OUTPUT", str(ROOT.parents[1] / "outputs" / "corrected_initial_comparison" / "full_batch_single"))).resolve()


@dataclass
class Config:
    architecture: str = "MobileNetV3-Small"
    pretrained_weights: str = "ImageNet IMAGENET1K_V1"
    img_size: int = 192
    emb_dim: int = 256
    l2_normalized_embedding: bool = True
    epochs: int = 100
    warmup_epochs: int = 2
    lr_backbone: float = 2e-4
    lr_head: float = 8e-4
    weight_decay: float = 1e-4
    min_lr_scale: float = 0.10
    grad_clip_norm: float = 5.0
    batch_p: int = 8
    batch_k: int = 4
    eval_batch_size: int = 128
    num_workers: int = 0
    seed: int = 42
    arc_s: float = 30.0
    arc_m: float = 0.35
    ce_label_smoothing: float = 0.05
    supcon_lambda: float = 0.03
    supcon_temp: float = 0.07
    supcon_mode: str = "single_view_embedding"
    proto_lambda: float = 0.10
    proto_source: str = "full_train_bank"
    loss_arm: str = "full"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model_selection: str = "ADR validation Rank-1, then ADR validation loss as tie-breaker"
    rq_policy: str = "Not loaded/evaluated until 100 epochs finish and best checkpoint is fixed"


class CropDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int, str]], transform, session: str,
                 two_views: bool = False):
        self.samples = list(samples)
        self.transform = transform
        self.session = session
        self.two_views = two_views
        self.labels = [sample[1] for sample in self.samples]
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(self.labels):
            self.by_label[label].append(index)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, sample_type = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.two_views:
            return self.transform(image), self.transform(image), label, self.session, path, sample_type
        return self.transform(image), label, self.session, path, sample_type


class SupConProjectionHead(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, 128))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.network(embeddings), dim=1)


def read_manifest_rows(split: str) -> list[dict[str, str]]:
    with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == split]


def rows_to_samples(rows: list[dict[str, str]], cow2idx: dict[str, int], kind: str):
    return [(row["crop_image"], cow2idx[row["cow_id"]], kind) for row in rows]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0].keys()) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not names:
            return
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_optimizer(cfg: Config, model: EmbeddingNet, head: ArcFaceHead,
                    projection_head: SupConProjectionHead | None = None):
    groups = [
            {"params": model.features.parameters(), "lr": cfg.lr_backbone},
            {"params": model.avgpool.parameters(), "lr": cfg.lr_backbone},
            {"params": model.fc.parameters(), "lr": cfg.lr_head},
            {"params": model.bn.parameters(), "lr": cfg.lr_head},
            {"params": head.parameters(), "lr": cfg.lr_head},
        ]
    if projection_head is not None:
        groups.append({"params": projection_head.parameters(), "lr": cfg.lr_head})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = build_cosine_scheduler(optimizer, cfg.warmup_epochs, cfg.epochs, cfg.min_lr_scale)
    return optimizer, scheduler


def train_one_epoch(cfg, model, head, loader, optimizer, loo_bank, projection_head=None):
    model.train()
    head.train()
    if projection_head is not None:
        projection_head.train()
    totals = Counter()
    for batch in loader:
        if projection_head is None:
            images, labels, _session, paths, _types = batch
            images2 = None
        else:
            images, images2, labels, _session, paths, _types = batch
        images = images.to(cfg.device, non_blocking=True)
        if images2 is not None:
            images2 = images2.to(cfg.device, non_blocking=True)
        labels = labels.to(cfg.device, non_blocking=True)
        embeddings = model(images)
        logits = head(embeddings, labels)
        arc = F.cross_entropy(logits, labels, label_smoothing=cfg.ce_label_smoothing)
        if cfg.supcon_lambda and projection_head is not None:
            embeddings2 = model(images2)
            projected = torch.cat([projection_head(embeddings), projection_head(embeddings2)], dim=0)
            supcon = supcon_loss(projected, torch.cat([labels, labels]), temperature=cfg.supcon_temp)
        elif cfg.supcon_lambda:
            supcon = supcon_loss(embeddings, labels, temperature=cfg.supcon_temp)
        else:
            supcon = arc.new_zeros(())
        if cfg.proto_lambda and cfg.proto_source == "batch_leave_one_out":
            proto = batch_leave_one_out_proto_loss(embeddings, labels)
        elif cfg.proto_lambda:
            proto = leave_one_out_proto_loss(embeddings, labels, paths, loo_bank)
        else:
            proto = arc.new_zeros(())
        loss = arc + cfg.supcon_lambda * supcon + cfg.proto_lambda * proto
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clipped_parameters = list(model.parameters()) + list(head.parameters())
        if projection_head is not None:
            clipped_parameters += list(projection_head.parameters())
        torch.nn.utils.clip_grad_norm_(clipped_parameters, cfg.grad_clip_norm)
        optimizer.step()
        count = images.size(0)
        for key, value in (("train_loss", loss), ("train_arc_loss", arc),
                           ("train_supcon_loss", supcon), ("train_proto_loss", proto)):
            totals[key] += float(value.item()) * count
        totals["count"] += count
    return {key: totals[key] / totals["count"] for key in totals if key != "count"}


@torch.no_grad()
def validation_metrics(cfg, model, head, val_loader, proto_bank, proto_valid_mask, projection_head=None):
    model.eval()
    head.eval()
    if projection_head is not None:
        projection_head.eval()
    total_loss = total_count = correct = margin_total = 0.0
    for images, labels, _session, _paths, _types in val_loader:
        images = images.to(cfg.device, non_blocking=True)
        labels = labels.to(cfg.device, non_blocking=True)
        embeddings = model(images)
        logits = head(embeddings, labels)
        arc = F.cross_entropy(logits, labels, label_smoothing=cfg.ce_label_smoothing)
        if cfg.supcon_lambda:
            contrast_embeddings = projection_head(embeddings) if projection_head is not None else embeddings
            supcon = supcon_loss(contrast_embeddings, labels, temperature=cfg.supcon_temp)
        else:
            supcon = arc.new_zeros(())
        proto = prototype_pull_loss(embeddings, labels, proto_bank, proto_valid_mask) if cfg.proto_lambda else arc.new_zeros(())
        loss = arc + cfg.supcon_lambda * supcon + cfg.proto_lambda * proto
        similarities = embeddings @ proto_bank.t()
        predictions = similarities.argmax(dim=1)
        genuine = similarities.gather(1, labels[:, None]).squeeze(1)
        other = similarities.clone()
        other.scatter_(1, labels[:, None], float("-inf"))
        margin_total += float((genuine - other.max(dim=1).values).sum().item())
        count = images.size(0)
        total_loss += float(loss.item()) * count
        total_count += count
        correct += float((predictions == labels).sum().item())
    return total_loss / total_count, correct / total_count, margin_total / total_count


def save_learning_curves(history: list[dict]) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="ADR train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="ADR validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Identification loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(epochs, [100 * row["val_rank1"] for row in history], color="tab:green")
    axes[1].set(xlabel="Epoch", ylabel="Rank-1 (%)", title="ADR validation Rank-1", ylim=(0, 100.5))
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT / "learning_curves.png", dpi=180)
    plt.close(figure)


def summary_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {key: float("nan") for key in ("count", "mean", "std", "min", "median", "max")}
    return {
        "count": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
        "min": float(values.min()), "median": float(np.median(values)), "max": float(values.max()),
    }


@torch.no_grad()
def final_rq_evaluation(cfg, model, cow2idx, train_samples, eval_transform,
                        checkpoint_path: Path | None = None,
                        gallery_source: str = "ADR train crops only"):
    # This is deliberately the first point where RQ rows and images are accessed.
    rq_rows = read_manifest_rows("test")
    rq_samples = rows_to_samples(rq_rows, cow2idx, "rq_query")
    proto_bank, valid_mask = build_proto_bank_from_samples(
        model, train_samples, eval_transform, len(cow2idx), cfg.eval_batch_size,
        cfg.num_workers, cfg.device,
    )
    if not bool(valid_mask.all().item()):
        raise RuntimeError("ADR-train prototype bank does not cover all 40 identities")

    rq_dataset = CropDataset(rq_samples, eval_transform, session="RQ")
    rq_loader = DataLoader(rq_dataset, batch_size=cfg.eval_batch_size, shuffle=False,
                           num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"))
    embeddings, true_labels, paths, _ = extract_embeddings(model, rq_loader, cfg.device)
    similarities = F.normalize(embeddings, dim=1) @ F.normalize(proto_bank.detach().cpu(), dim=1).t()
    predicted_labels = similarities.argmax(dim=1)
    y_true = true_labels.numpy()
    y_pred = predicted_labels.numpy()
    sim = similarities.numpy()
    labels = np.arange(len(cow2idx))
    idx2cow = {index: cow for cow, index in cow2idx.items()}

    rank1 = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    ap_per_id = [float(average_precision_score(y_true == label, sim[:, label])) for label in labels]
    macro_ap = float(np.mean(ap_per_id))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    genuine = sim[np.arange(len(y_true)), y_true]
    masked = sim.copy()
    masked[np.arange(len(y_true)), y_true] = -np.inf
    best_impostor = masked.max(axis=1)
    margins = genuine - best_impostor
    predicted_similarity = sim[np.arange(len(y_true)), y_pred]
    correct_mask = y_true == y_pred

    per_image = []
    for index, path in enumerate(paths):
        per_image.append({
            "crop_image": path, "true_cow_id": idx2cow[int(y_true[index])],
            "predicted_cow_id": idx2cow[int(y_pred[index])], "correct": bool(correct_mask[index]),
            "genuine_similarity": f"{genuine[index]:.8f}",
            "best_impostor_similarity": f"{best_impostor[index]:.8f}",
            "genuine_margin": f"{margins[index]:.8f}",
            "predicted_similarity": f"{predicted_similarity[index]:.8f}",
        })
    write_csv(OUTPUT / "rq_per_image_predictions.csv", per_image)
    write_csv(OUTPUT / "rq_misclassifications.csv", [row for row in per_image if not row["correct"]],
              fieldnames=list(per_image[0].keys()))

    per_id = []
    for label in labels:
        count = int(support[label])
        correct = int(matrix[label, label])
        per_id.append({
            "cow_id": idx2cow[int(label)], "query_count": count, "correct_count": correct,
            "accuracy": correct / count if count else 0.0,
            "precision": float(precision[label]), "recall": float(recall[label]), "f1": float(f1[label]),
            "ap": ap_per_id[label],
        })
    write_csv(OUTPUT / "rq_per_id_metrics.csv", per_id)

    cm_rows = []
    cow_ids = [idx2cow[index] for index in labels]
    for label, values in zip(cow_ids, matrix.tolist()):
        cm_rows.append({"true_cow_id": label, **{cow: value for cow, value in zip(cow_ids, values)}})
    write_csv(OUTPUT / "rq_confusion_matrix.csv", cm_rows)

    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(xticks=labels, yticks=labels, xticklabels=cow_ids, yticklabels=cow_ids,
             xlabel="Predicted identity", ylabel="True identity", title="RQ independent-test confusion matrix")
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=6)
    plt.setp(axis.get_yticklabels(), fontsize=6)
    figure.tight_layout()
    figure.savefig(OUTPUT / "rq_confusion_matrix.png", dpi=200)
    plt.close(figure)

    pair_counts = Counter((idx2cow[int(t)], idx2cow[int(p)]) for t, p in zip(y_true, y_pred) if t != p)
    pair_rows = [
        {"true_cow_id": true, "predicted_cow_id": pred, "count": count}
        for (true, pred), count in pair_counts.most_common()
    ]
    write_csv(OUTPUT / "rq_error_pairs.csv", pair_rows,
              fieldnames=["true_cow_id", "predicted_cow_id", "count"])

    similarity_stats = {
        "genuine_all": summary_stats(genuine),
        "best_impostor_all": summary_stats(best_impostor),
        "genuine_margin_all": summary_stats(margins),
        "genuine_correct": summary_stats(genuine[correct_mask]),
        "genuine_misclassified": summary_stats(genuine[~correct_mask]),
        "margin_misclassified": summary_stats(margins[~correct_mask]),
    }
    write_json(OUTPUT / "rq_similarity_statistics.json", similarity_stats)
    safe_torch_save({
        "prototypes": proto_bank.detach().cpu(), "valid_mask": valid_mask.detach().cpu(),
        "cow2idx": cow2idx, "source_split": gallery_source,
        "checkpoint": str(checkpoint_path or OUTPUT / "best.pt"),
    }, OUTPUT / "adr_train_prototypes.pt")
    metrics = {
        "evaluation": "RQ independent test (query only)",
        "rank1_accuracy": rank1, "macro_f1": macro_f1, "macro_ap": macro_ap,
        "query_count": int(len(y_true)), "identity_count": len(cow2idx),
        "correct_count": int(correct_mask.sum()), "misclassification_count": int((~correct_mask).sum()),
        "gallery_prototype_source": gallery_source,
        "gallery_image_count": len(train_samples),
        "rq_used_for_training_validation_selection_or_tuning": False,
        "best_checkpoint": str(checkpoint_path or OUTPUT / "best.pt"),
        "similarity_statistics": similarity_stats,
    }
    write_json(OUTPUT / "rq_test_metrics.json", metrics)
    return metrics


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite identification run: {OUTPUT}")
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    OUTPUT.mkdir(parents=True)
    cfg = Config()
    cfg.seed = int(os.environ.get("LOO_SEED", cfg.seed))
    arm = os.environ.get("LOO_LOSS_ARM", "full")
    if arm == "arcface":
        cfg.supcon_lambda = 0.0
        cfg.proto_lambda = 0.0
    elif arm == "arcface_supcon":
        cfg.proto_lambda = 0.0
    elif arm == "arcface_proto":
        cfg.supcon_lambda = 0.0
    elif arm != "full":
        raise ValueError(f"Unknown LOO_LOSS_ARM: {arm}")
    cfg.loss_arm = arm
    cfg.proto_source = os.environ.get("LOO_PROTO_SOURCE", "full_train_bank")
    if cfg.proto_source not in {"full_train_bank", "batch_leave_one_out"}:
        raise ValueError(f"Unknown LOO_PROTO_SOURCE: {cfg.proto_source}")
    cfg.supcon_mode = os.environ.get("LOO_SUPCON_MODE", "single_view_embedding")
    if cfg.supcon_mode not in {"single_view_embedding", "two_view_projection"}:
        raise ValueError(f"Unknown LOO_SUPCON_MODE: {cfg.supcon_mode}")
    if cfg.supcon_mode == "two_view_projection" and not cfg.supcon_lambda:
        raise ValueError("Two-view SupCon mode requires an active SupCon loss")
    selection = os.environ.get("LOO_MODEL_SELECTION", "rank1_then_loss")
    if selection not in {"rank1_then_loss", "rank1_then_margin"}:
        raise ValueError(f"Unknown LOO_MODEL_SELECTION: {selection}")
    cfg.model_selection = ("ADR validation Rank-1, then ADR validation cosine margin as tie-breaker"
                           if selection == "rank1_then_margin" else
                           "ADR validation Rank-1, then ADR validation loss as tie-breaker")
    initialization = os.environ.get("LOO_INITIALIZATION", "imagenet")
    if initialization not in {"imagenet", "scratch"}:
        raise ValueError(f"Unknown LOO_INITIALIZATION: {initialization}")
    cfg.pretrained_weights = "ImageNet IMAGENET1K_V1" if initialization == "imagenet" else "none (scratch)"
    if os.environ.get("LOO_PILOT_EPOCHS"):
        cfg.epochs = int(os.environ["LOO_PILOT_EPOCHS"])
    write_json(OUTPUT / "config.json", asdict(cfg))
    seed_everything(cfg.seed)

    # Only ADR rows are read before training/model selection is complete.
    train_rows = read_manifest_rows("train")
    val_rows = read_manifest_rows("val")
    cow_ids = sorted({row["cow_id"] for row in train_rows})
    cow2idx = {cow_id: index for index, cow_id in enumerate(cow_ids)}
    if len(cow2idx) != 40 or any(row["cow_id"] not in cow2idx for row in val_rows):
        raise RuntimeError("ADR train/validation crops do not contain the same 40 initial identities")

    train_samples = rows_to_samples(train_rows, cow2idx, "adr_train")
    val_samples = rows_to_samples(val_rows, cow2idx, "adr_validation")
    train_transform = build_transforms(cfg.img_size, train=True)
    eval_transform = build_transforms(cfg.img_size, train=False)
    train_dataset = CropDataset(train_samples, train_transform, session="ADR",
                                two_views=cfg.supcon_mode == "two_view_projection")
    val_dataset = CropDataset(val_samples, eval_transform, session="ADR")
    sampler = BalancedClassBatchSampler(train_dataset, cfg.batch_p, cfg.batch_k, seed=cfg.seed)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=cfg.num_workers,
                              pin_memory=cfg.device.startswith("cuda"))
    val_loader = DataLoader(val_dataset, batch_size=cfg.eval_batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"))

    model = EmbeddingNet(cfg.emb_dim, pretrained=initialization == "imagenet").to(cfg.device)
    head = ArcFaceHead(cfg.emb_dim, len(cow2idx), cfg.arc_s, cfg.arc_m).to(cfg.device)
    projection_head = (SupConProjectionHead(cfg.emb_dim).to(cfg.device)
                       if cfg.supcon_mode == "two_view_projection" else None)
    optimizer, scheduler = build_optimizer(cfg, model, head, projection_head)
    history = []
    best_score = (-1.0, float("-inf"))
    best_epoch = None

    for epoch in range(1, cfg.epochs + 1):
        loo_bank = build_leave_one_out_bank(
            model, train_samples, eval_transform, len(cow2idx), cfg.eval_batch_size,
            cfg.num_workers, cfg.device,
        ) if cfg.proto_lambda and cfg.proto_source == "full_train_bank" else None
        learning_rate = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(
            cfg, model, head, train_loader, optimizer, loo_bank, projection_head
        )
        updated_proto, updated_valid = build_proto_bank_from_samples(
            model, train_samples, eval_transform, len(cow2idx), cfg.eval_batch_size,
            cfg.num_workers, cfg.device,
        )
        val_loss, val_rank1, val_margin = validation_metrics(
            cfg, model, head, val_loader, updated_proto, updated_valid, projection_head
        )
        row = {"epoch": epoch, "lr_backbone": learning_rate, **train_stats,
               "val_loss": val_loss, "val_rank1": val_rank1, "val_margin": val_margin}
        history.append(row)
        current_score = (val_rank1, val_margin if selection == "rank1_then_margin" else -val_loss)
        payload = checkpoint_payload(cfg, model, head, extra={
            "epoch": epoch, "train_cow2idx": cow2idx,
            "model_selection_source": "ADR validation only", "val_rank1": val_rank1,
            "val_loss": val_loss, "val_margin": val_margin,
        })
        if projection_head is not None:
            payload["projection_head_state"] = projection_head.state_dict()
        safe_torch_save(payload, OUTPUT / "last.pt")
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            safe_torch_save(payload, OUTPUT / "best.pt")
        scheduler.step()
        write_json(OUTPUT / "history.json", history)
        write_csv(OUTPUT / "history.csv", history)
        print(
            f"[ID][E{epoch:03d}/100] train={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_rank1={100 * val_rank1:.2f}% "
            f"best_epoch={best_epoch}", flush=True,
        )

    save_learning_curves(history)
    best = safe_torch_load(OUTPUT / "best.pt", map_location=cfg.device)
    model.load_state_dict(best["model_state"])
    head.load_state_dict(best["head_state"])
    model.eval()
    metrics = final_rq_evaluation(cfg, model, cow2idx, train_samples, eval_transform)
    training_summary = {
        "best_epoch": int(best["epoch"]), "best_adr_val_rank1": float(best["val_rank1"]),
        "best_adr_val_loss": float(best["val_loss"]),
        "best_adr_val_margin": float(best["val_margin"]), "last_epoch": cfg.epochs,
        "adr_train_count": len(train_samples), "adr_validation_count": len(val_samples),
        "identity_count": len(cow2idx), "rq_evaluated_after_best_was_fixed": True,
        "rq_rank1_accuracy": metrics["rank1_accuracy"], "rq_macro_f1": metrics["macro_f1"],
        "rq_macro_ap": metrics["macro_ap"],
        "peak_gpu_allocated_mb": (torch.cuda.max_memory_allocated() / (1024 * 1024)
                                   if cfg.device.startswith("cuda") else 0.0),
    }
    write_json(OUTPUT / "training_summary.json", training_summary)
    print(json.dumps(training_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
