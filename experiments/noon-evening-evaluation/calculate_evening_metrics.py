"""Compute Section 3.4 metrics for the Replay checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score


ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get("LOO_BASE_DIR", str(ROOT.parents[1] / "outputs" / "corrected_initial_comparison" / "full_batch_single"))).resolve()
RUN = Path(os.environ.get("HANWOO_REPLAY_OUTPUT", str(ROOT.parents[1] / "outputs" / "corrected_incremental_batch_20261210"))).resolve()
OUT = Path(os.environ.get("HANWOO_EVENING_OUTPUT", str(ROOT.parents[1] / "outputs" / "section34_evening_metrics_20261219"))).resolve()
os.environ["LOO_BASE_DIR"] = str(BASE)
os.environ.setdefault("TORCH_HOME", str(ROOT.parents[1] / "cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parents[1] / "cache" / "matplotlib"))
os.chdir(ROOT)

sys.path.insert(0, str(ROOT.parents[1] / "experiments" / "incremental-learning" / "reference-replay"))
import incremental_loo as inc  # noqa: E402


def evaluate(seed: int, pilot: bool) -> tuple[list[dict], list[dict], dict]:
    cfg = inc.Config("proposed", "replay", "representative3", seed, 3)
    paths = inc.paths_for(RUN, inc.run_key(cfg))
    state = inc.safe_torch_load(paths["ckpt"] / "session_08.pt", map_location=cfg.device)
    _, _, cow2idx, idx2cow, old_rows = inc.load_context(cfg)
    model = inc.EmbeddingNet(cfg.emb_dim, pretrained=False).to(cfg.device)
    model.load_state_dict(state["model_state"])
    model.eval()
    registration = inc.read_csv(paths["manifest"] / "registration_manifest.csv")
    gallery = inc.base_gallery(old_rows) + [
        (r["image_path"], cow2idx[r["cow_id"]], "gallery") for r in registration
    ]
    if len(gallery) != 216 or len({x[1] for x in gallery}) != 72:
        raise ValueError("Expected 216 gallery images for 72 IDs")
    transform = inc.build_transforms(cfg.img_size, train=False)
    loader = inc.build_loader_for_samples(gallery, transform, cfg.eval_batch_size, 0)
    with torch.inference_mode():
        gemb, glabels, _, _ = inc.extract_embeddings(model, loader, cfg.device)
    classes = sorted(glabels.unique().tolist())
    prototypes = torch.stack([
        F.normalize(F.normalize(gemb[glabels == c], dim=1).mean(0), dim=0)
        for c in classes
    ])
    class_to_col = {c: i for i, c in enumerate(classes)}
    records, cows, summaries = [], [], []
    for condition, split in (("Test", "incremental_test"),
                             ("Additional test", "corss-session robustness test")):
        queries = [
            (str(p.resolve()), cow2idx[f"cow_{i:04d}"], "query")
            for i in range(41, 73)
            for p in inc.images(inc.DATA_ROOT / split / f"cow_{i:04d}")
        ]
        if pilot:
            queries = queries[:64]
        loader = inc.build_loader_for_samples(queries, transform, cfg.eval_batch_size, 0)
        start = time.perf_counter()
        with torch.inference_mode():
            qemb, qlabels, qpaths, _ = inc.extract_embeddings(model, loader, cfg.device)
        sim = (F.normalize(qemb, dim=1) @ prototypes.T).numpy()
        yt = qlabels.numpy()
        predicted_col = np.argmax(sim, axis=1)
        yp = np.asarray(classes)[predicted_col]
        true_col = np.asarray([class_to_col[int(x)] for x in yt])
        true_sim = sim[np.arange(len(yt)), true_col]
        wrong = sim.copy()
        wrong[np.arange(len(yt)), true_col] = -np.inf
        max_wrong = wrong.max(axis=1)
        margin = true_sim - max_wrong
        ap = None if pilot else float(np.mean([
            average_precision_score(yt == c, sim[:, class_to_col[c]]) * 100
            for c in range(40, 72)
        ]))
        rank1 = 100 * float(np.mean(yt == yp))
        f1 = None if pilot else 100 * float(f1_score(
            yt, yp, labels=list(range(40, 72)), average="macro", zero_division=0
        ))
        summaries.append({
            "seed": seed, "condition": condition, "query_count": len(yt),
            "rank1_pct": rank1, "macro_f1_pct": f1, "macro_ap_pct": ap,
            "true_id_cosine_image_mean": float(true_sim.mean()),
            "similarity_margin_image_mean": float(margin.mean()),
            "inference_seconds": time.perf_counter() - start,
        })
        if not pilot:
            for i, path in enumerate(qpaths):
                records.append({
                    "seed": seed, "condition": condition, "path": path,
                    "true_id": idx2cow[int(yt[i])], "predicted_id": idx2cow[int(yp[i])],
                    "true_id_cosine": float(true_sim[i]),
                    "best_wrong_cosine": float(max_wrong[i]),
                    "similarity_margin": float(margin[i]),
                })
            for c in range(40, 72):
                mask = yt == c
                cows.append({
                    "seed": seed, "condition": condition, "cow_id": idx2cow[c],
                    "n_queries": int(mask.sum()),
                    "rank1_pct": 100 * float(np.mean(yp[mask] == c)),
                    "true_id_cosine_mean": float(true_sim[mask].mean()),
                    "similarity_margin_mean": float(margin[mask].mean()),
                })
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records, cows, summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    all_records, all_cows, all_summary = [], [], []
    for seed in (101,) if args.pilot else inc.SEEDS:
        records, cows, summaries = evaluate(seed, args.pilot)
        all_records.extend(records)
        all_cows.extend(cows)
        all_summary.extend(summaries)
        for row in summaries:
            print(row, flush=True)
    if torch.cuda.is_available():
        print("peak_allocated_MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
    if not args.pilot:
        existing = inc.read_csv(RUN / "06_metrics" / "evening_query_predictions.csv")
        expected = {(int(r["seed"]), r["condition"], r["path"]): r["predicted_id"]
                    for r in existing}
        if len(all_records) != len(existing) or any(
            expected.get((r["seed"], r["condition"], r["path"])) != r["predicted_id"]
            for r in all_records
        ):
            raise ValueError("Recomputed predictions differ from the saved evening evaluation")
        write_csv(OUT / "per_query_scores.csv", all_records)
        write_csv(OUT / "per_cattle_scores.csv", all_cows)
        (OUT / "per_seed_metrics.json").write_text(
            json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
