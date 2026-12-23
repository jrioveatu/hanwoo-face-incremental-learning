from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import train_identification_loo as identification


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved initial checkpoint on the RQ test set.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gallery", choices=("representative3", "full_train"), required=True)
    parser.add_argument("--crosswalk", type=Path)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve(strict=True)
    identification.MANIFEST = args.manifest.resolve(strict=True)
    identification.OUTPUT = args.output.resolve()
    if identification.OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {identification.OUTPUT}")

    cfg = identification.Config()
    checkpoint = identification.safe_torch_load(checkpoint_path, map_location=cfg.device)
    cow2idx = checkpoint["train_cow2idx"]
    if len(cow2idx) != 40:
        raise ValueError("Initial evaluation requires 40 identities")
    if args.gallery == "full_train":
        train_rows = identification.read_manifest_rows("train")
        train_samples = identification.rows_to_samples(train_rows, cow2idx, "adr_train")
        if len(train_samples) != 998:
            raise ValueError("Full-train evaluation requires 998 ADR training gallery images")
        gallery_source = "ADR train crops only"
    else:
        if args.crosswalk is None:
            parser.error("--crosswalk is required for the representative3 gallery")
        with args.crosswalk.resolve(strict=True).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        train_samples = [(row["image_path"], int(row["model_class_index"]), "gallery") for row in rows]
        counts = {index: 0 for index in cow2idx.values()}
        for _, index, _ in train_samples:
            if index not in counts:
                raise ValueError(f"Unknown class index in crosswalk: {index}")
            counts[index] += 1
        if len(train_samples) != 120 or any(count != 3 for count in counts.values()):
            raise ValueError("Representative-3 evaluation requires three images per ID (120 total)")
        gallery_source = "Three selected registration images per initial ID"

    model = identification.EmbeddingNet(cfg.emb_dim, pretrained=False).to(cfg.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    eval_transform = identification.build_transforms(cfg.img_size, train=False)
    identification.OUTPUT.mkdir(parents=True)
    metrics = identification.final_rq_evaluation(
        cfg, model, cow2idx, train_samples, eval_transform,
        checkpoint_path=checkpoint_path, gallery_source=gallery_source,
    )
    print(json.dumps({
        "rank1_accuracy": metrics["rank1_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_ap": metrics["macro_ap"],
        "gallery_image_count": metrics["gallery_image_count"],
        "gallery_prototype_source": metrics["gallery_prototype_source"],
        "query_count": metrics["query_count"],
        "output": str(identification.OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
