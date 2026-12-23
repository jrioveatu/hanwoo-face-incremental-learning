"""Evaluate registered identities and incremental accuracy retention."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from common import EmbeddingNet, build_loader_for_samples, extract_embeddings
from shared.io import write_csv

@torch.no_grad()
def evaluate(
    cfg: Config,
    model: EmbeddingNet,
    gallery_samples,
    query_samples,
    eval_transform,
    current_labels: set[int],
    seen_new_labels: set[int],
    task_sets: list[set[int]],
    idx2cow: dict[int, str],
    per_id_path: Path,
):
    """Build class prototypes, score queries, and save per-identity metrics."""
    gallery_start = time.perf_counter()
    gallery_loader = build_loader_for_samples(gallery_samples, eval_transform, cfg.eval_batch_size, cfg.num_workers)
    gallery_emb, gallery_labels, _gallery_paths, _ = extract_embeddings(model, gallery_loader, cfg.device)
    gallery_emb = F.normalize(gallery_emb, dim=1)
    class_labels = sorted(gallery_labels.unique().tolist())
    prototypes = []
    for label in class_labels:
        idx = (gallery_labels == label).nonzero(as_tuple=False).view(-1)
        prototypes.append(F.normalize(gallery_emb[idx].mean(dim=0), dim=0))
    prototype_matrix = torch.stack(prototypes)
    prototype_labels = torch.tensor(class_labels, dtype=torch.long)
    gallery_time = time.perf_counter() - gallery_start

    eval_start = time.perf_counter()
    query_loader = build_loader_for_samples(query_samples, eval_transform, cfg.eval_batch_size, cfg.num_workers)
    query_emb, query_labels, query_paths, _ = extract_embeddings(model, query_loader, cfg.device)
    similarities = F.normalize(query_emb, dim=1) @ prototype_matrix.t()
    predictions = prototype_labels[similarities.argmax(dim=1)]
    y_true = query_labels.numpy()
    y_pred = predictions.numpy()
    correct = y_true == y_pred
    similarity_scores = similarities.numpy()
    ap_by_class = [float(average_precision_score(y_true == label, similarity_scores[:, pos]))
                   for pos, label in enumerate(class_labels)]

    def acc(labels: set[int]):
        mask = np.isin(y_true, list(labels))
        return float(correct[mask].mean()) if mask.any() else None

    def pct(value: float | None):
        return None if value is None else 100 * value

    previous = seen_new_labels - current_labels
    metrics = {
        "old_acc": pct(acc(set(range(40)))),
        "current_new_acc": pct(acc(current_labels)),
        "previous_new_acc": pct(acc(previous)),
        "cumulative_new_acc": pct(acc(seen_new_labels)),
        "all_acc": 100 * float(correct.mean()),
        "macro_f1": 100 * float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0)),
        "macro_ap": 100 * float(np.mean(ap_by_class)),
        "query_count": int(len(y_true)),
        "correct": int(correct.sum()),
    }
    task_acc = [pct(acc(labels)) for labels in task_sets]
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=class_labels, zero_division=0)
    per_id = []
    for pos, label in enumerate(class_labels):
        mask = y_true == label
        per_id.append({
            "cow_id": idx2cow[label], "group": "Old" if label < 40 else "New",
            "accuracy": 100 * float(correct[mask].mean()), "num_test_images": int(support[pos]),
            "correct": int(correct[mask].sum()), "incorrect": int(mask.sum() - correct[mask].sum()),
            "precision": 100 * float(precision[pos]), "recall": 100 * float(recall[pos]),
            "f1": 100 * float(f1[pos]),
            "ap": 100 * ap_by_class[pos],
        })
    write_csv(per_id_path, per_id)
    eval_time = time.perf_counter() - eval_start
    return metrics, task_acc, gallery_time, eval_time, len(gallery_samples), int(prototype_matrix.numel() * prototype_matrix.element_size())

def continual_metrics(task_matrix: list[list[float | None]], session: int) -> tuple[float, float]:
    """Calculate average incremental accuracy and forgetting through a task."""
    current = task_matrix[session]
    bwt = []
    forgetting = []
    for task in range(session):
        diagonal = task_matrix[task][task]
        bwt.append(current[task] - diagonal)
        prior = [task_matrix[row][task] for row in range(task, session) if task_matrix[row][task] is not None]
        forgetting.append(max(prior) - current[task])
    return (float(np.mean(bwt)) if bwt else 0.0, float(np.mean(forgetting)) if forgetting else 0.0)
