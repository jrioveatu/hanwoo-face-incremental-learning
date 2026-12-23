"""Construct incremental-learning optimizer and learning-rate schedule."""
from __future__ import annotations

import torch
from common import ArcFaceHead, EmbeddingNet, build_cosine_scheduler

def optimizer_and_scheduler(cfg: Config, model: EmbeddingNet, head: ArcFaceHead):
    """Create AdamW parameter groups and the configured cosine schedule."""
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": cfg.lr_backbone},
            {"params": model.avgpool.parameters(), "lr": cfg.lr_backbone},
            {"params": model.fc.parameters(), "lr": cfg.lr_head},
            {"params": model.bn.parameters(), "lr": cfg.lr_head},
            {"params": head.parameters(), "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )
    return optimizer, build_cosine_scheduler(optimizer, cfg.warmup_epochs, cfg.inc_epochs, cfg.min_lr_scale)
