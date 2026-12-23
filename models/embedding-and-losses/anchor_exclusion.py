"""Detached, image-specific leave-one-out prototypes for the R2 experiment."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from common import build_loader_for_samples, extract_embeddings


@dataclass
class LeaveOneOutBank:
    class_sums: torch.Tensor
    class_counts: torch.Tensor
    image_embeddings: dict[str, torch.Tensor]
    image_labels: dict[str, int]


@torch.no_grad()
def build_leave_one_out_bank(model, samples, transform, num_classes, batch_size, num_workers, device):
    loader = build_loader_for_samples(samples, transform, batch_size, num_workers)
    embeddings, labels, paths, _ = extract_embeddings(model, loader, device)
    embeddings = F.normalize(embeddings.float(), dim=1)
    sums = torch.zeros(num_classes, embeddings.shape[1], dtype=embeddings.dtype)
    counts = torch.zeros(num_classes, dtype=torch.long)
    image_embeddings = {}
    image_labels = {}
    for embedding, label, path in zip(embeddings, labels.tolist(), paths):
        key = str(Path(path).resolve())
        if key in image_embeddings:
            raise ValueError(f"Duplicate sample path in leave-one-out bank: {key}")
        sums[label] += embedding
        counts[label] += 1
        image_embeddings[key] = embedding
        image_labels[key] = int(label)
    if not torch.all(counts[labels.unique()] >= 2):
        raise ValueError("Leave-one-out prototype requires at least two images per class")
    return LeaveOneOutBank(sums.to(device), counts.to(device), image_embeddings, image_labels)


def leave_one_out_proto_loss(embeddings, labels, paths, bank):
    excluded = []
    for label, path in zip(labels.tolist(), paths):
        key = str(Path(path).resolve())
        if key not in bank.image_embeddings:
            raise KeyError(f"Anchor absent from prototype bank: {key}")
        if bank.image_labels[key] != label:
            raise ValueError(f"Anchor label mismatch: {key}")
        excluded.append(bank.image_embeddings[key])
    excluded = torch.stack(excluded).to(embeddings.device)
    means = (bank.class_sums[labels] - excluded) / (bank.class_counts[labels] - 1).unsqueeze(1)
    targets = F.normalize(means, dim=1).detach()
    return (1.0 - (embeddings * targets).sum(dim=1)).mean()


def batch_leave_one_out_proto_loss(embeddings, labels):
    """Current-batch class means excluding each anchor, with peer gradients."""
    num_classes = int(labels.max().item()) + 1
    counts = torch.bincount(labels, minlength=num_classes)
    if torch.any(counts[labels] < 2):
        raise ValueError("Batch leave-one-out prototype requires two images per sampled class")
    sums = embeddings.new_zeros((num_classes, embeddings.shape[1]))
    sums.index_add_(0, labels, embeddings)
    means = (sums[labels] - embeddings) / (counts[labels] - 1).unsqueeze(1)
    targets = F.normalize(means, dim=1)
    return (1.0 - (embeddings * targets).sum(dim=1)).mean()
