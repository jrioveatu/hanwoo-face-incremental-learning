from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Sample = Tuple[str, int, str]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_csv_rows(csv_path: str | Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_txt_lines(path: str | Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def safe_torch_load(path: str | Path, map_location: str | torch.device):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def safe_torch_save(obj, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    torch.save(obj, path)


def write_json(path: str | Path, payload) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv(path: str | Path, rows: Sequence[Dict]) -> None:
    ensure_dir(Path(path).parent)
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def find_images_recursive(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted([path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS])


def chunk_list(items: Sequence[str], chunk_size: int) -> List[List[str]]:
    return [list(items[i:i + chunk_size]) for i in range(0, len(items), chunk_size)]


class RandomLightingScale:
    def __init__(self, p: float = 0.35, factors: Sequence[float] = (0.7, 0.85, 1.15, 1.35)):
        self.p = p
        self.factors = tuple(factors)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return image
        return ImageEnhance.Brightness(image).enhance(random.choice(self.factors))


class RandomGamma:
    def __init__(self, p: float = 0.25, gamma_range: Tuple[float, float] = (0.8, 1.3)):
        self.p = p
        self.gamma_range = gamma_range

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return image
        gamma = random.uniform(*self.gamma_range)
        arr = np.array(image).astype(np.float32) / 255.0
        arr = np.power(arr, gamma)
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                RandomLightingScale(),
                RandomGamma(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=6, translate=(0.03, 0.03), scale=(0.96, 1.04)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


class BaseSplitDataset(Dataset):
    def __init__(
        self,
        base_split_csv: str | Path,
        split_name: str,
        transform=None,
        cow2idx_override: Optional[Dict[str, int]] = None,
        sample_type: str = "base",
    ):
        self.transform = transform
        self.sample_type = sample_type
        rows = [row for row in load_csv_rows(base_split_csv) if row["split"] == split_name]
        if not rows:
            raise RuntimeError(f"No rows found for split='{split_name}' in {base_split_csv}")

        all_cows = sorted({row["cow_id"] for row in rows})
        if cow2idx_override is None:
            self.cow2idx = {cow_id: idx for idx, cow_id in enumerate(all_cows)}
        else:
            self.cow2idx = dict(cow2idx_override)

        self.samples: List[Tuple[str, int, str, str]] = []
        for row in rows:
            cow_id = row["cow_id"]
            if cow_id not in self.cow2idx:
                continue
            illum = "illum_0"
            for part in Path(row["image_path"]).parts:
                if part.lower().startswith("illum_"):
                    illum = part
                    break
            self.samples.append((row["image_path"], self.cow2idx[cow_id], illum, sample_type))

        self.labels = [label for _, label, _, _ in self.samples]
        self.by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label, _, _) in enumerate(self.samples):
            self.by_label[label].append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, illum, sample_type = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, illum, path, sample_type


class TypedLabeledDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], transform=None):
        self.samples = list(samples)
        self.transform = transform
        self.labels = [label for _, label, _ in self.samples]
        self.by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label, _) in enumerate(self.samples):
            self.by_label[label].append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, sample_type = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, path, sample_type


class BalancedClassBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        dataset: BaseSplitDataset | TypedLabeledDataset,
        batch_p: int,
        batch_k: int,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_p = batch_p
        self.batch_k = batch_k
        self.labels = sorted(dataset.by_label.keys())
        self.seed = seed
        self.iteration = 0
        if steps_per_epoch is None:
            batch_size = max(1, batch_p * batch_k)
            self.steps_per_epoch = max(1, math.ceil(len(dataset) / batch_size))
        else:
            self.steps_per_epoch = steps_per_epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1
        for _ in range(self.steps_per_epoch):
            if len(self.labels) >= self.batch_p:
                chosen_labels = rng.sample(self.labels, self.batch_p)
            else:
                chosen_labels = [rng.choice(self.labels) for _ in range(self.batch_p)]

            batch = []
            for label in chosen_labels:
                indices = self.dataset.by_label[label]
                if len(indices) >= self.batch_k:
                    batch.extend(rng.sample(indices, self.batch_k))
                else:
                    batch.extend(rng.choices(indices, k=self.batch_k))
            yield batch


class EmbeddingNet(nn.Module):
    def __init__(self, emb_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_dim = backbone.classifier[0].in_features
        self.fc = nn.Linear(in_dim, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)
        nn.init.normal_(self.fc.weight, std=0.01)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.features(images)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.bn(self.fc(x))
        return F.normalize(x, dim=1)


class ArcFaceHead(nn.Module):
    def __init__(self, emb_dim: int, num_classes: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        weight = F.normalize(self.weight, dim=1)
        cosine = F.linear(emb, weight).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.m)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = cosine * (1.0 - one_hot) + target * one_hot
        return logits * self.s

    def forward_logits_no_margin(self, emb: torch.Tensor) -> torch.Tensor:
        weight = F.normalize(self.weight, dim=1)
        return F.linear(emb, weight) * self.s


def expand_arcface_head(old_head: ArcFaceHead, new_num_classes: int) -> ArcFaceHead:
    emb_dim = old_head.weight.shape[1]
    new_head = ArcFaceHead(emb_dim=emb_dim, num_classes=new_num_classes, s=old_head.s, m=old_head.m)
    with torch.no_grad():
        old_class_count = old_head.weight.shape[0]
        new_head.weight[:old_class_count].copy_(old_head.weight.data)
    return new_head


def build_cosine_scheduler(optimizer, warmup_epochs: int, total_epochs: int, min_lr_scale: float):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        t = epoch - warmup_epochs
        total = max(1, total_epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * t / total))
        return min_lr_scale + (1.0 - min_lr_scale) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    batch_size = emb.size(0)
    sim = torch.matmul(emb, emb.t()) / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float().to(emb.device)
    eye = torch.eye(batch_size, device=emb.device)
    mask = mask * (1.0 - eye)

    exp_sim = torch.exp(sim) * (1.0 - eye)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
    pos_count = mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return torch.tensor(0.0, device=emb.device)
    loss = -(mask[valid] * log_prob[valid]).sum(dim=1) / (pos_count[valid] + 1e-12)
    return loss.mean()


def prototype_pull_loss(
    emb: torch.Tensor,
    labels: torch.Tensor,
    proto_bank: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    targets = proto_bank[labels]
    similarities = (emb * targets).sum(dim=1)
    if valid_mask is None:
        return (1.0 - similarities).mean()
    valid = valid_mask[labels]
    if not valid.any():
        return torch.tensor(0.0, device=emb.device)
    return (1.0 - similarities[valid]).mean()


def distillation_kl(new_logits: torch.Tensor, old_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    teacher_probs = F.softmax(old_logits / temperature, dim=1)
    student_log_probs = F.log_softmax(new_logits / temperature, dim=1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)


def feature_distillation_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(student_emb, teacher_emb, dim=1).mean()


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: str,
):
    model.eval()
    all_embs, all_labels, all_paths, all_types = [], [], [], []
    for batch in loader:
        if len(batch) == 5:
            images, labels, _illum, paths, sample_types = batch
        else:
            images, labels, paths, sample_types = batch
        images = images.to(device, non_blocking=True)
        emb = model(images).detach().cpu()
        all_embs.append(emb)
        all_labels.append(labels.cpu())
        all_paths.extend(list(paths))
        all_types.extend(list(sample_types))
    return torch.cat(all_embs, dim=0), torch.cat(all_labels, dim=0), all_paths, all_types


def build_loader_for_samples(
    samples: Sequence[Sample],
    transform,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    dataset = TypedLabeledDataset(samples, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


@torch.no_grad()
def build_proto_bank_from_samples(
    model: nn.Module,
    samples: Sequence[Sample],
    transform,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not samples:
        proto_bank = torch.zeros((num_classes, model.fc.out_features), device=device)
        valid_mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
        return proto_bank, valid_mask

    loader = build_loader_for_samples(samples, transform, batch_size, num_workers)
    embs, labels, _, _ = extract_embeddings(model, loader, device)
    embs = F.normalize(embs, dim=1)
    proto_bank = torch.zeros((num_classes, embs.shape[1]), dtype=embs.dtype)
    valid_mask = torch.zeros(num_classes, dtype=torch.bool)
    for label in sorted(labels.unique().tolist()):
        idx = (labels == label).nonzero(as_tuple=False).view(-1)
        proto = F.normalize(embs[idx].mean(dim=0), dim=0)
        proto_bank[label] = proto
        valid_mask[label] = True
    return proto_bank.to(device), valid_mask.to(device)


@torch.no_grad()
def nearest_proto_accuracy_from_samples(
    model: nn.Module,
    gallery_samples: Sequence[Sample],
    query_samples: Sequence[Sample],
    transform,
    batch_size: int,
    num_workers: int,
    device: str,
) -> float:
    if not gallery_samples or not query_samples:
        return 0.0
    gallery_loader = build_loader_for_samples(gallery_samples, transform, batch_size, num_workers)
    query_loader = build_loader_for_samples(query_samples, transform, batch_size, num_workers)
    g_emb, g_labels, _, _ = extract_embeddings(model, gallery_loader, device)
    q_emb, q_labels, _, _ = extract_embeddings(model, query_loader, device)
    g_emb = F.normalize(g_emb, dim=1)
    q_emb = F.normalize(q_emb, dim=1)

    classes = sorted(g_labels.unique().tolist())
    protos, proto_labels = [], []
    for label in classes:
        idx = (g_labels == label).nonzero(as_tuple=False).view(-1)
        protos.append(F.normalize(g_emb[idx].mean(dim=0), dim=0))
        proto_labels.append(label)

    proto_mat = torch.stack(protos, dim=0)
    proto_labels = torch.tensor(proto_labels, dtype=torch.long)
    similarities = q_emb @ proto_mat.t()
    preds = proto_labels[torch.argmax(similarities, dim=1)]
    return (preds == q_labels).float().mean().item()


def split_gallery_query(samples: Sequence[Sample], gallery_per_class: int = 1) -> Tuple[List[Sample], List[Sample]]:
    by_label: Dict[int, List[Sample]] = defaultdict(list)
    for sample in samples:
        by_label[sample[1]].append(sample)
    gallery, query = [], []
    for label in sorted(by_label):
        class_samples = sorted(by_label[label], key=lambda item: item[0])
        gallery.extend(class_samples[:gallery_per_class])
        query.extend(class_samples[gallery_per_class:])
    return gallery, query


def build_base_memory_samples(memory_csv: str | Path, cow2idx: Dict[str, int]) -> List[Sample]:
    out: List[Sample] = []
    for row in load_csv_rows(memory_csv):
        cow_id = row["cow_id"]
        if cow_id in cow2idx:
            out.append((row["image_path"], cow2idx[cow_id], "memory"))
    return out


def build_base_test_samples(base_split_csv: str | Path, cow2idx: Dict[str, int]) -> List[Sample]:
    out: List[Sample] = []
    for row in load_csv_rows(base_split_csv):
        if row["split"] != "test":
            continue
        cow_id = row["cow_id"]
        if cow_id in cow2idx:
            out.append((row["image_path"], cow2idx[cow_id], "old_query"))
    return out


def build_incremental_test_samples(incremental_test_csv: str | Path, all_cow2idx: Dict[str, int]) -> List[Sample]:
    out: List[Sample] = []
    for row in load_csv_rows(incremental_test_csv):
        cow_id = row["cow_id"]
        if cow_id in all_cow2idx:
            out.append((row["image_path"], all_cow2idx[cow_id], "new_query"))
    return out


def build_rep_view_gallery_samples(
    rep_csv: str | Path,
    all_cow2idx: Dict[str, int],
    mode: str,
) -> Tuple[List[Sample], Dict[int, List[Sample]]]:
    valid_modes = {"front", "left", "right", "representative3"}
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {sorted(valid_modes)}, got {mode!r}")

    gallery_samples: List[Sample] = []
    per_class_gallery: Dict[int, List[Sample]] = {}
    for row in load_csv_rows(rep_csv):
        cow_id = row["cow_id"]
        label = all_cow2idx[cow_id]
        if mode == "front":
            class_gallery = [(row["front_path"], label, "current")]
        elif mode == "left":
            class_gallery = [(row["left_path"], label, "current")]
        elif mode == "right":
            class_gallery = [(row["right_path"], label, "current")]
        else:
            class_gallery = [
                (row["front_path"], label, "current"),
                (row["left_path"], label, "current"),
                (row["right_path"], label, "current"),
            ]
        gallery_samples.extend(class_gallery)
        per_class_gallery[label] = class_gallery
    return gallery_samples, per_class_gallery


def build_random3_gallery_samples(
    random3_csv: str | Path,
    all_cow2idx: Dict[str, int],
) -> Tuple[List[Sample], Dict[int, List[Sample]]]:
    gallery_samples: List[Sample] = []
    per_class_gallery: Dict[int, List[Sample]] = {}
    for row in load_csv_rows(random3_csv):
        cow_id = row["cow_id"]
        label = all_cow2idx[cow_id]
        class_gallery = [
            (row["shot_1_path"], label, "current"),
            (row["shot_2_path"], label, "current"),
            (row["shot_3_path"], label, "current"),
        ]
        gallery_samples.extend(class_gallery)
        per_class_gallery[label] = class_gallery
    return gallery_samples, per_class_gallery


def evaluate_incremental_metrics(
    model: nn.Module,
    eval_transform,
    old_gallery_samples: Sequence[Sample],
    old_query_samples: Sequence[Sample],
    new_gallery_samples: Sequence[Sample],
    new_query_samples: Sequence[Sample],
    batch_size: int,
    num_workers: int,
    device: str,
) -> Dict[str, float]:
    old_acc = nearest_proto_accuracy_from_samples(
        model, old_gallery_samples, old_query_samples, eval_transform, batch_size, num_workers, device
    )
    new_acc = nearest_proto_accuracy_from_samples(
        model, new_gallery_samples, new_query_samples, eval_transform, batch_size, num_workers, device
    )
    all_gallery = list(old_gallery_samples) + list(new_gallery_samples)
    all_query = list(old_query_samples) + list(new_query_samples)
    all_acc = nearest_proto_accuracy_from_samples(
        model, all_gallery, all_query, eval_transform, batch_size, num_workers, device
    )
    return {
        "old_accuracy": old_acc,
        "new_accuracy": new_acc,
        "all_accuracy": all_acc,
        "average_accuracy": (old_acc + new_acc) / 2.0,
    }


def sample_incremental_task(
    incremental_pool_dir: str | Path,
    task_ids: Sequence[str],
    all_cow2idx: Dict[str, int],
    shot_n: int,
    seed: int,
) -> Tuple[List[Sample], List[Sample], Dict[int, List[Sample]]]:
    rng = random.Random(seed)
    gallery_samples: List[Sample] = []
    query_samples: List[Sample] = []
    per_class_gallery: Dict[int, List[Sample]] = {}
    for cow_id in task_ids:
        class_dir = Path(incremental_pool_dir) / cow_id
        images = find_images_recursive(class_dir)
        if len(images) <= shot_n:
            raise ValueError(f"{cow_id} has only {len(images)} images, but shot={shot_n}")
        chosen = rng.sample(images, shot_n)
        chosen_set = {str(path.resolve()) for path in chosen}
        remain = [path for path in images if str(path.resolve()) not in chosen_set]
        label = all_cow2idx[cow_id]
        class_gallery = [(path.as_posix(), label, "current") for path in chosen]
        class_query = [(path.as_posix(), label, "new_query") for path in remain]
        gallery_samples.extend(class_gallery)
        query_samples.extend(class_query)
        per_class_gallery[label] = class_gallery
    return gallery_samples, query_samples, per_class_gallery


@torch.no_grad()
def select_herding_exemplars(
    model: nn.Module,
    per_class_gallery: Dict[int, List[Sample]],
    eval_transform,
    exemplars_per_class: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> List[Sample]:
    selected: List[Sample] = []
    for label, samples in sorted(per_class_gallery.items()):
        if len(samples) <= exemplars_per_class:
            selected.extend([(path, cls, "memory") for path, cls, _kind in samples])
            continue
        loader = build_loader_for_samples(samples, eval_transform, batch_size, num_workers)
        embs, labels, paths, _ = extract_embeddings(model, loader, device)
        assert labels.unique().numel() == 1 and int(labels[0]) == label
        embs = F.normalize(embs, dim=1)
        mean_emb = F.normalize(embs.mean(dim=0), dim=0)
        scores = torch.mv(embs, mean_emb)
        best_indices = torch.argsort(scores, descending=True)[:exemplars_per_class].tolist()
        for idx in best_indices:
            selected.append((paths[idx], label, "memory"))
    return selected


def clone_frozen_teacher(model: nn.Module, head: ArcFaceHead, device: str) -> Tuple[nn.Module, ArcFaceHead]:
    teacher_model = deepcopy(model).to(device).eval()
    teacher_head = deepcopy(head).to(device).eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
    for param in teacher_head.parameters():
        param.requires_grad = False
    return teacher_model, teacher_head


def checkpoint_payload(
    cfg,
    model: nn.Module,
    head: ArcFaceHead,
    extra: Optional[Dict] = None,
) -> Dict:
    payload = {
        "cfg": asdict(cfg) if dataclass_is_instance(cfg) else cfg,
        "model_state": model.state_dict(),
        "head_state": head.state_dict(),
    }
    if extra:
        payload.update(extra)
    return payload


def dataclass_is_instance(value) -> bool:
    return hasattr(value, "__dataclass_fields__")
