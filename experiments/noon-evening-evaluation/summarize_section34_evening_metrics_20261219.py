"""Summarize noon and evening identification scores without re-inference."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HANWOO_EVENING_OUTPUT", str(ROOT.parents[1] / "outputs" / "section34_evening_metrics_20261219"))).resolve()
SEEDS = (101, 202, 303, 404)
CONDITIONS = ("Test", "Additional test")
MC = 240_000


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def signflip(differences: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(np.mean(differences)))
    extreme = 0
    for _ in range(MC // 10_000):
        signs = 2 * rng.integers(0, 2, (10_000, len(differences)), dtype=np.int8) - 1
        null = np.abs(signs.astype(float) @ differences / len(differences))
        extreme += int(np.count_nonzero(null >= observed - 1e-12))
    return (extreme + 1) / (MC + 1)


def bootstrap(differences: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(differences), (30_000, len(differences)))
    return [float(x) for x in np.quantile(differences[choices].mean(1), [0.025, 0.975])]


def main() -> None:
    rows = json.loads((OUT / "per_seed_metrics.json").read_text(encoding="utf-8"))
    cattle = read_csv(OUT / "per_cattle_scores.csv")
    by_seed = {(r["seed"], r["condition"]): r for r in rows}
    result = {"methods": {
        "checkpoint_family": "corrected_incremental_batch_20261210/04_checkpoints/proposed__representative3__replay__m3__seed*/session_08.pt",
        "gallery": "216 registration images; 72 normalized prototypes",
        "queries": {"Test": 992, "Additional test": 1026},
        "macro_ap": "one-vs-rest AP for each of 32 new IDs from the condition's new-cattle queries; cosine score to each corresponding prototype; arithmetic mean across IDs",
        "cosine_and_margin": "true-ID cosine; true-ID cosine minus maximum of the other 71 registered prototypes; image mean for reported value",
        "aggregation": "four seed means and sample SD; matched seed differences",
        "similarity_test": "32 cattle-level noon-evening differences, averaged across four seeds; two-sided 240000 sign flips; unadjusted p; 30000 paired cattle bootstrap draws",
    }, "metrics": {}}
    metrics = (
        ("rank1_pct", "%"), ("macro_f1_pct", "%"), ("macro_ap_pct", "%"),
        ("true_id_cosine_image_mean", "cosine"), ("similarity_margin_image_mean", "cosine"),
    )
    lines = [
        "# Section 3.4 noon and evening identification results", "",
        "The four Replay runs use 72 gallery identities with three images each. The query sets contain 992 noon and 1,026 evening images from 32 new cattle.", "",
        "Macro-AP is the mean one-vs-rest AP across the 32 new identities in each condition. True-ID cosine is similarity to the correct prototype; the margin subtracts the highest similarity among the other 71 prototypes.", "",
        "| Metric | Noon test | Evening additional test | Mean paired-seed decrease |",
        "|---|---:|---:|---:|",
    ]
    for metric, unit in metrics:
        day = np.asarray([float(by_seed[s, CONDITIONS[0]][metric]) for s in SEEDS])
        evening = np.asarray([float(by_seed[s, CONDITIONS[1]][metric]) for s in SEEDS])
        drop = day - evening
        result["metrics"][metric] = {
            "unit": unit, "day_by_seed": day.tolist(), "evening_by_seed": evening.tolist(),
            "day_mean": float(day.mean()), "day_sample_sd": float(day.std(ddof=1)),
            "evening_mean": float(evening.mean()), "evening_sample_sd": float(evening.std(ddof=1)),
            "paired_seed_drop_mean": float(drop.mean()),
            "paired_seed_drop_sample_sd": float(drop.std(ddof=1)),
        }
        digits = 2 if unit == "%" else 4
        label = {"rank1_pct": "Rank-1 (%)", "macro_f1_pct": "Macro-F1 (%)",
                 "macro_ap_pct": "Macro-AP (%)", "true_id_cosine_image_mean": "True-ID cosine",
                 "similarity_margin_image_mean": "Similarity margin"}[metric]
        lines.append(
            f"| {label} | {day.mean():.{digits}f} ± {day.std(ddof=1):.{digits}f} | "
            f"{evening.mean():.{digits}f} ± {evening.std(ddof=1):.{digits}f} | "
            f"{drop.mean():.{digits}f} ± {drop.std(ddof=1):.{digits}f} |"
        )
    lines += ["", "Cattle-level noon-minus-evening differences are averaged across four seeds before testing. P-values are unadjusted; intervals use 30,000 paired cattle-level bootstrap resamples.", "",
              "| Metric | Mean cattle-level difference | 95% confidence interval | Two-sided sign-flip p |",
              "|---|---:|---:|---:|"]
    for metric, seed in (("true_id_cosine_mean", 3401), ("similarity_margin_mean", 3402)):
        differences = []
        for cow_id in sorted({r["cow_id"] for r in cattle}):
            by_cow = {(int(r["seed"]), r["condition"]): float(r[metric])
                      for r in cattle if r["cow_id"] == cow_id}
            differences.append(float(np.mean([
                by_cow[s, CONDITIONS[0]] - by_cow[s, CONDITIONS[1]] for s in SEEDS
            ])))
        d = np.asarray(differences)
        p = signflip(d, seed)
        ci = bootstrap(d, seed)
        result["metrics"][metric] = {
            "n_cattle": len(d), "mean_cattle_difference": float(d.mean()),
            "ci_95_paired_cattle_bootstrap_30000": ci,
            "p_two_sided_signflip_240000_unadjusted": p,
        }
        label = "True-ID cosine" if metric == "true_id_cosine_mean" else "Similarity margin"
        lines.append(f"| {label} | {d.mean():.4f} | {ci[0]:.4f} ~ {ci[1]:.4f} | {p:.6f} |")
    lines += ["", "Inputs: `per_seed_metrics.json`, `per_cattle_scores.csv`, and `per_query_scores.csv`. Inference and scoring: `calculate_section34_evening_metrics_20261219.py`. Summary and tests: `summarize_section34_evening_metrics_20261219.py`.", ""]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
