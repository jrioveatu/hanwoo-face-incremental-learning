"""Analyze the experiments reported in the manuscript.

Read-only inputs; outputs are confined to this directory. No training is run.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import os

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("HANWOO_RESULTS_ROOT", str(HERE.parents[1] / "outputs"))).resolve()
SEEDS = (101, 202, 303, 404)
MC = 240_000
ALPHA = 0.05

CONDITIONS = {
    "methods_25epoch": {
        "Replay": ("corrected_incremental_batch_20261210", "proposed__representative3__replay__m3"),
        "New-only": ("corrected_incremental_methods_20261210", "method_comparison__representative3__new_only__m3"),
        "Distillation": ("corrected_incremental_methods_20261210", "method_comparison__representative3__distillation__m3"),
        "Cumulative joint": ("corrected_incremental_methods_20261210", "method_comparison__representative3__cumulative_joint__m3"),
    },
    "methods_1500updates": {
        "Replay": ("corrected_incremental_matched_20261210", "matched_1500__representative3__replay__m3"),
        "New-only": ("corrected_incremental_matched_20261210", "matched_1500__representative3__new_only__m3"),
        "Distillation": ("corrected_incremental_matched_20261210", "matched_1500__representative3__distillation__m3"),
    },
    "chunk_25epoch": {
        "S2": ("corrected_chunk_order_stage5_20261210", "controlled_group_s2__representative3__replay__m3"),
        "S4": ("corrected_incremental_batch_20261210", "proposed__representative3__replay__m3"),
        "S8": ("corrected_chunk_order_stage5_20261210", "controlled_group_s8__representative3__replay__m3"),
        "S16": ("corrected_chunk_order_stage5_20261210", "controlled_group_s16__representative3__replay__m3"),
        "S32": ("corrected_chunk_order_stage5_20261210", "controlled_group_s32__representative3__replay__m3"),
    },
    "chunk_1500updates": {
        "S2": ("corrected_chunk_matched_five_20261218", "controlled_group_matched_s2__representative3__replay__m3"),
        "S4": ("corrected_chunk_matched_five_20261218", "controlled_group_matched_s4__representative3__replay__m3"),
        "S8": ("corrected_chunk_matched_five_20261218", "controlled_group_matched_s8__representative3__replay__m3"),
        "S16": ("corrected_chunk_matched_five_20261218", "controlled_group_matched_s16__representative3__replay__m3"),
        "S32": ("corrected_chunk_matched_five_20261218", "controlled_group_matched_s32__representative3__replay__m3"),
    },
    "registration_order": {
        "O0": ("corrected_incremental_batch_20261210", "proposed__representative3__replay__m3"),
        **{
            f"O{i}": ("corrected_chunk_order_stage5_20261210", f"registration_order_o{i}__representative3__replay__m3")
            for i in range(1, 5)
        },
    },
    "registration_selection": {
        "Representative-3": ("corrected_incremental_batch_20261210", "proposed__representative3__replay__m3"),
        "Random-3": ("corrected_sensitivity_stage5_20261210", "registration_comparison__random3__replay__m3"),
    },

}


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def paths(directory: str, key: str, seed: int) -> tuple[Path, Path]:
    run = ROOT / directory / "06_metrics" / f"{key}__seed{seed}"
    final_path = run / "final_metrics.json"
    if not final_path.is_file():
        raise FileNotFoundError(final_path)
    final = json.loads(final_path.read_text(encoding="utf-8"))
    per_id_path = run / f"session_{int(final['session']):02d}_per_id.csv"
    if not per_id_path.is_file():
        raise FileNotFoundError(per_id_path)
    return final_path, per_id_path


def load_data() -> dict:
    data = {}
    for family, conditions in CONDITIONS.items():
        data[family] = {}
        for name, (directory, key) in conditions.items():
            by_seed = {}
            for seed in SEEDS:
                fpath, cpath = paths(directory, key, seed)
                final = json.loads(fpath.read_text(encoding="utf-8"))
                cows = {r["cow_id"]: r for r in read_csv(cpath)}
                if len(cows) != 72 or {r["group"] for r in cows.values()} != {"Old", "New"}:
                    raise ValueError(f"Unexpected final cow set: {cpath}")
                for group, metric in (("Old", "old_acc"), ("New", "cumulative_new_acc")):
                    relevant = [r for r in cows.values() if r["group"] == group]
                    observed = 100 * sum(int(r["correct"]) for r in relevant) / sum(int(r["num_test_images"]) for r in relevant)
                    if not math.isclose(observed, float(final[metric]), abs_tol=1e-9):
                        raise ValueError(f"Per-cow and final metric mismatch: {fpath}, {metric}")
                observed_f1 = float(np.mean([float(row["f1"]) for row in cows.values()]))
                if not math.isclose(observed_f1, float(final["macro_f1"]), abs_tol=1e-9):
                    raise ValueError(f"Per-cow Macro-F1 mismatch: {fpath}")
                by_seed[seed] = {"final": final, "cows": cows, "source": str(fpath)}
            data[family][name] = by_seed
    return data


def holm(pvalues: list[float]) -> list[float]:
    out = [0.0] * len(pvalues)
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        out[index] = running
    return out


def paired_signflip(differences: np.ndarray, *seed_parts: object) -> dict:
    differences = np.asarray(differences, dtype=float)
    n = differences.size
    observed = abs(float(differences.mean()))
    if n <= 20:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=float)
        null = np.abs(signs @ differences / n)
        extreme = int(np.count_nonzero(null >= observed - 1e-12))
        return {"p": extreme / len(null), "permutations": len(null), "mode": "exact"}
    rng = np.random.default_rng(stable_seed(*seed_parts))
    extreme = 0
    for batch_size in [10_000] * (MC // 10_000):
        signs = 2 * rng.integers(0, 2, size=(batch_size, n), dtype=np.int8) - 1
        null = np.abs(signs.astype(np.float64) @ differences / n)
        extreme += int(np.count_nonzero(null >= observed - 1e-12))
    return {"p": (extreme + 1) / (MC + 1), "permutations": MC, "mode": "Monte Carlo"}


def bootstrap_ci(differences: np.ndarray, *seed_parts: object) -> list[float]:
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(stable_seed(*seed_parts, "bootstrap"))
    indices = rng.integers(0, len(differences), size=(30_000, len(differences)))
    means = differences[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def bonferroni_simultaneous_ci(differences: np.ndarray, pair_count: int) -> list[float]:
    """Return a 95% familywise paired-t interval over one metric's condition pairs."""
    differences = np.asarray(differences, dtype=float)
    if differences.size != len(SEEDS) or pair_count < 1:
        raise ValueError("Expected four matched seeds and at least one comparison")
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    if sd == 0:
        return [mean, mean]
    sem = sd / math.sqrt(differences.size)
    critical = float(stats.t.ppf(1 - ALPHA / (2 * pair_count), differences.size - 1))
    return [mean - critical * sem, mean + critical * sem]


def cow_pair(data: dict, family: str, a: str, b: str, group: str) -> dict:
    first = data[family][a]
    second = data[family][b]
    ids = sorted(cow for cow, row in first[SEEDS[0]]["cows"].items() if group == "All" or row["group"] == group)
    expected = {"Old": 40, "New": 32, "All": 72}[group]
    if len(ids) != expected:
        raise ValueError((family, a, b, group, len(ids)))
    differences = []
    for cow in ids:
        by_seed = []
        for seed in SEEDS:
            row_a = first[seed]["cows"][cow]
            row_b = second[seed]["cows"][cow]
            if row_a["num_test_images"] != row_b["num_test_images"]:
                raise ValueError(f"Unequal query counts for {cow}: {family}/{a}/{b}")
            by_seed.append(float(row_a["accuracy"]) - float(row_b["accuracy"]))
        differences.append(float(np.mean(by_seed)))
    d = np.asarray(differences)
    test = paired_signflip(d, family, a, b, group)
    return {
        "family": family, "a": a, "b": b, "metric": group,
        "n_cattle": len(ids), "mean_cattle_difference_pp": float(d.mean()),
        "p_raw": test["p"], "permutations": test["permutations"], "p_mode": test["mode"],
        "ci_95_cattle_bootstrap_30000_pp": bootstrap_ci(d, family, a, b, group),
    }


def all_cow_tests(data: dict) -> list[dict]:
    results = []
    for family, conditions in CONDITIONS.items():
        names = list(conditions)
        for group in ("Old", "New", "All"):
            pairs = [cow_pair(data, family, a, b, group) for a, b in itertools.combinations(names, 2)]
            adjusted = holm([r["p_raw"] for r in pairs])
            for row, p in zip(pairs, adjusted):
                row["p_holm_all_pairs"] = p
                row["significant_0_05"] = p < ALPHA
            results.extend(pairs)
    return results


def macro_f1_cluster_tests(data: dict) -> list[dict]:
    """Paired cattle-cluster permutation of class-F1 contributions.

    Each cattle's F1 is computed from its full image cluster. The mean of these
    72 contributions reproduces the reported Macro-F1 exactly. Four training
    seed values are averaged per cattle before paired sign flips.
    """
    results = []
    for family, conditions in CONDITIONS.items():
        pairs = []
        for a, b in itertools.combinations(conditions, 2):
            first, second = data[family][a], data[family][b]
            cows = sorted(first[SEEDS[0]]["cows"])
            if len(cows) != 72:
                raise ValueError((family, len(cows)))
            differences = np.asarray([
                float(np.mean([
                    float(first[seed]["cows"][cow]["f1"])
                    - float(second[seed]["cows"][cow]["f1"])
                    for seed in SEEDS
                ]))
                for cow in cows
            ])
            test = paired_signflip(differences, family, a, b, "Macro-F1-cluster")
            pairs.append({
                "family": family, "metric": "Macro-F1", "a": a, "b": b,
                "n_cattle": len(cows),
                "mean_cattle_difference_pp": float(differences.mean()),
                "p_raw": test["p"], "permutations": test["permutations"],
                "ci_95_cattle_bootstrap_30000_pp":
                    bootstrap_ci(differences, family, a, b, "Macro-F1-cluster"),
            })
        adjusted = holm([row["p_raw"] for row in pairs])
        for row, p in zip(pairs, adjusted):
            row["p_holm_all_pairs"] = p
            row["significant_0_05"] = p < ALPHA
        results.extend(pairs)
    return results


def friedman_exact(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    ranks = np.vstack([stats.rankdata(row, method="average") for row in values])
    factor = 12.0 / (n * k * (k + 1))

    def q(rank_sums: tuple[float, ...] | np.ndarray) -> float:
        return float(factor * np.square(rank_sums).sum() - 3.0 * n * (k + 1))

    observed = q(ranks.sum(axis=0))
    distribution = {tuple([0.0] * k): 1}
    for row in ranks:
        permutations = Counter(itertools.permutations(row.tolist()))
        if sum(permutations.values()) != math.factorial(k):
            raise AssertionError("Permutation multiplicity mismatch")
        updated = defaultdict(int)
        for current, count in distribution.items():
            for permutation, multiplicity in permutations.items():
                key = tuple(round(current[i] + permutation[i], 10) for i in range(k))
                updated[key] += count * multiplicity
        distribution = updated
    total = math.factorial(k) ** n
    if sum(distribution.values()) != total:
        raise AssertionError("Friedman exact total mismatch")
    extreme = sum(count for rank_sums, count in distribution.items() if q(rank_sums) >= observed - 1e-10)
    return {"Q": observed, "p_raw": extreme / total, "permutations": total}


def friedman_mc(values: np.ndarray, *seed_parts: object) -> dict:
    """Submitted-method Monte Carlo label permutations within each matched seed."""
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    ranks = np.vstack([stats.rankdata(row, method="average") for row in values])
    factor = 12.0 / (n * k * (k + 1))
    observed = factor * np.square(ranks.sum(axis=0)).sum() - 3.0 * n * (k + 1)
    rng = np.random.default_rng(stable_seed(*seed_parts, "friedman-mc"))
    extreme = 0
    for _ in range(MC // 10_000):
        rank_sums = np.zeros((10_000, k), dtype=float)
        for row in ranks:
            permuted = np.argsort(rng.random((10_000, k)), axis=1)
            rank_sums += row[permuted]
        null = factor * np.square(rank_sums).sum(axis=1) - 3.0 * n * (k + 1)
        extreme += int(np.count_nonzero(null >= observed - 1e-10))
    return {"p_mc_240000": (extreme + 1) / (MC + 1), "mc_permutations": MC}


def process_tests(data: dict) -> tuple[list[dict], list[dict]]:
    omnibus = []
    pairs = []
    for family, conditions in CONDITIONS.items():
        family_omnibus = []
        for metric_key, metric_name in (("AIA", "AIA"), ("forgetting", "Average forgetting")):
            names = [name for name in conditions if not (family.startswith("chunk") and metric_key == "forgetting" and name == "S32")]
            values = np.asarray([
                [float(data[family][name][seed]["final"][metric_key]) for name in names]
                for seed in SEEDS
            ])
            exact = friedman_exact(values)
            record = {"family": family, "metric": metric_name, "conditions": names, **exact}
            if family.startswith("chunk") or family == "registration_order":
                record.update(friedman_mc(values, family, metric_name))
            family_omnibus.append(record)
            family_pairs = []
            for ia, ib in itertools.combinations(range(len(names)), 2):
                d = values[:, ia] - values[:, ib]
                sign = paired_signflip(d, family, metric_name, names[ia], names[ib])
                t = stats.ttest_rel(values[:, ia], values[:, ib])
                record = {
                    "family": family, "metric": metric_name, "a": names[ia], "b": names[ib],
                    "mean_seed_difference_pp": float(d.mean()), "p_exact_seed": sign["p"],
                    "p_t_raw": float(t.pvalue) if np.isfinite(t.pvalue) else None,
                    "n_seeds": len(SEEDS),
                }
                if family == "registration_order" and metric_key == "AIA":
                    pair_count = math.comb(len(names), 2)
                    record["bonferroni_simultaneous_95_ci_pp"] = bonferroni_simultaneous_ci(d, pair_count)
                    record["simultaneous_ci_pair_count"] = pair_count
                family_pairs.append(record)
            adjusted_exact = holm([r["p_exact_seed"] for r in family_pairs])
            adjusted_t = holm([r["p_t_raw"] if r["p_t_raw"] is not None else 1.0 for r in family_pairs])
            for row, ep, tp in zip(family_pairs, adjusted_exact, adjusted_t):
                row["p_exact_holm"] = ep
                row["p_t_holm"] = tp
                row["exact_significant_0_05"] = ep < ALPHA
                row["t_significant_0_05"] = tp < ALPHA
            pairs.extend(family_pairs)
        adjusted = holm([r["p_raw"] for r in family_omnibus])
        for row, p in zip(family_omnibus, adjusted):
            row["p_holm_two_metrics"] = p
            row["significant_0_05"] = p < ALPHA
        if "p_mc_240000" in family_omnibus[0]:
            adjusted_mc = holm([r["p_mc_240000"] for r in family_omnibus])
            for row, p in zip(family_omnibus, adjusted_mc):
                row["p_mc_holm_two_metrics"] = p
        omnibus.extend(family_omnibus)
    return omnibus, pairs


def seed_metric_pairs(data: dict) -> list[dict]:
    """Supplementary run-level tests for reported final metrics."""
    out = []
    for family, conditions in CONDITIONS.items():
        names = list(conditions)
        for metric in ("old_acc", "cumulative_new_acc", "all_acc", "macro_f1", "macro_ap"):
            family_pairs = []
            for a, b in itertools.combinations(names, 2):
                d = np.asarray([
                    float(data[family][a][seed]["final"][metric]) - float(data[family][b][seed]["final"][metric])
                    for seed in SEEDS
                ])
                family_pairs.append({
                    "family": family, "metric": metric, "a": a, "b": b,
                    "mean_seed_difference_pp": float(d.mean()),
                    "p_exact_seed": paired_signflip(d, family, metric, a, b)["p"],
                })
            adjusted = holm([r["p_exact_seed"] for r in family_pairs])
            for row, p in zip(family_pairs, adjusted):
                row["p_exact_holm"] = p
                row["significant_0_05"] = p < ALPHA
            out.extend(family_pairs)
    return out


def chunk_budget_interaction(data: dict) -> dict:
    # Compare the S2-S32 cattle-level contrast before and after update matching.
    differences = []
    source = data["chunk_25epoch"]["S2"][SEEDS[0]]["cows"]
    ids = sorted(cow for cow, row in source.items() if row["group"] == "New")
    for cow in ids:
        by_seed = []
        for seed in SEEDS:
            fixed = data["chunk_25epoch"]
            matched = data["chunk_1500updates"]
            fixed_gap = float(fixed["S2"][seed]["cows"][cow]["accuracy"]) - float(fixed["S32"][seed]["cows"][cow]["accuracy"])
            matched_gap = float(matched["S2"][seed]["cows"][cow]["accuracy"]) - float(matched["S32"][seed]["cows"][cow]["accuracy"])
            by_seed.append(matched_gap - fixed_gap)
        differences.append(float(np.mean(by_seed)))
    d = np.asarray(differences)
    test = paired_signflip(d, "chunk", "budget-interaction", "New")
    return {
        "metric": "Cumulative-New accuracy",
        "contrast": "(matched S2-S32) minus (25epoch S2-S32)",
        "mean_cattle_change_pp": float(d.mean()),
        "p_raw_cattle_signflip": test["p"],
        "permutations": test["permutations"],
        "ci_95_cattle_bootstrap_30000_pp": bootstrap_ci(d, "chunk", "budget-interaction", "New"),
        "n_cattle": len(ids),
    }


def evening_cluster_test() -> dict:
    path = ROOT / "corrected_incremental_batch_20261210" / "06_metrics" / "evening_query_predictions.csv"
    rows = read_csv(path)
    labels = [f"cow_{i:04d}" for i in range(41, 73)]
    label_to_i = {name: i for i, name in enumerate(labels)}
    correct_count = np.zeros((4, 2, 32), dtype=np.int32)
    query_count = np.zeros_like(correct_count)
    true_count = np.zeros((4, 2, 32, 32), dtype=np.int32)
    pred_count = np.zeros_like(true_count)
    true_positive = np.zeros_like(true_count)
    for row in rows:
        seed_i = SEEDS.index(int(row["seed"]))
        cond_i = 0 if row["condition"] == "Test" else 1
        cow_i = label_to_i[row["true_id"]]
        query_count[seed_i, cond_i, cow_i] += 1
        correct_count[seed_i, cond_i, cow_i] += int(row["predicted_id"] == row["true_id"])
        true_count[seed_i, cond_i, cow_i, cow_i] += 1
        if row["predicted_id"] in label_to_i:
            pred_i = label_to_i[row["predicted_id"]]
            pred_count[seed_i, cond_i, cow_i, pred_i] += 1
            if pred_i == cow_i:
                true_positive[seed_i, cond_i, cow_i, pred_i] += 1

    def macro_f1(tp: np.ndarray, pred: np.ndarray, true: np.ndarray) -> np.ndarray:
        numerator = 2.0 * tp
        denominator = pred + true
        return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0).mean(axis=-1)

    def observed_f1(condition: int) -> np.ndarray:
        return macro_f1(
            true_positive[:, condition].sum(axis=1),
            pred_count[:, condition].sum(axis=1),
            true_count[:, condition].sum(axis=1),
        )

    day = observed_f1(0)
    evening = observed_f1(1)
    observed = float(np.mean(day - evening))
    if not np.all(day > evening):
        raise ValueError("Unexpected evening Macro-F1 direction")
    rng = np.random.default_rng(stable_seed("evening", "cattle-cluster", "Macro-F1"))
    extreme = 0
    for _ in range(MC // 2_000):
        swaps = rng.integers(0, 2, size=(2_000, 32), dtype=np.int8).astype(float)
        signed = 1.0 - swaps
        differences = np.zeros(2_000, dtype=float)
        for seed_i in range(4):
            stats_for_conditions = []
            for array in (true_positive, pred_count, true_count):
                day_array = array[seed_i, 0]
                evening_array = array[seed_i, 1]
                first = signed @ day_array + swaps @ evening_array
                second = signed @ evening_array + swaps @ day_array
                stats_for_conditions.append((first, second))
            a = macro_f1(*(x[0] for x in stats_for_conditions))
            b = macro_f1(*(x[1] for x in stats_for_conditions))
            differences += (a - b) / 4
        extreme += int(np.count_nonzero(np.abs(differences) >= abs(observed) - 1e-12))
    paired_pp = (day - evening) * 100
    mean = float(paired_pp.mean())
    sd = float(paired_pp.std(ddof=1))
    seed_signflip = paired_signflip(paired_pp, "evening", "Macro-F1", "four-seeds")
    t_crit = float(stats.t.ppf(0.975, 3))
    accuracy_day = 100 * correct_count[:, 0].sum(axis=1) / query_count[:, 0].sum(axis=1)
    accuracy_evening = 100 * correct_count[:, 1].sum(axis=1) / query_count[:, 1].sum(axis=1)
    accuracy_cow_differences = 100 * (
        correct_count[:, 0] / query_count[:, 0] - correct_count[:, 1] / query_count[:, 1]
    ).mean(axis=0)
    accuracy_test = paired_signflip(accuracy_cow_differences, "evening", "accuracy")
    reported = read_csv(ROOT / "corrected_incremental_batch_20261210" / "06_metrics" / "time_of_day.csv")
    reported_main_macro = [
        float(next(row for row in reported if int(row["seed"]) == seed and row["dataset"] == "RQ")["new_macro_f1"])
        for seed in SEEDS
    ]
    if not np.allclose(
        [float(next(row for row in reported if int(row["seed"]) == seed and row["dataset"] == "NTS")["new_macro_f1"]) for seed in SEEDS],
        evening * 100, atol=1e-9
    ):
        raise ValueError("Evening Macro-F1 does not reproduce time_of_day.csv")
    return {
        "metric": "Macro-F1", "day_f1_by_seed": day.tolist(), "evening_f1_by_seed": evening.tolist(),
        "day_new_query_only_f1_mean_pct": float(day.mean() * 100),
        "day_full72_query_per_id_f1_mean_pct": float(np.mean(reported_main_macro)),
        "evening_new_query_only_f1_mean_pct": float(evening.mean() * 100),
        "mean_paired_drop_pp": mean, "sd_paired_drop_pp": sd,
        "paired_seed_t_95ci_pp": [mean - t_crit * sd / 2, mean + t_crit * sd / 2],
        "p_exact_four_seed_signflip": seed_signflip["p"],
        "p_cattle_cluster_swap_240000": (extreme + 1) / (MC + 1),
        "rank1_accuracy": {
            "day_mean_pct": float(accuracy_day.mean()),
            "evening_mean_pct": float(accuracy_evening.mean()),
            "mean_paired_seed_drop_pp": float((accuracy_day - accuracy_evening).mean()),
            "mean_cattle_drop_pp": float(accuracy_cow_differences.mean()),
            "p_cattle_signflip_240000": accuracy_test["p"],
            "ci_95_cattle_bootstrap_30000_pp": bootstrap_ci(accuracy_cow_differences, "evening", "accuracy"),
        },
        "permutations": MC, "same_cow_swaps_across_seeds": True,
        "source": str(path),
    }


def evening_macro_ap_exact_test() -> dict:
    """Compare noon and evening Macro-AP over the same four training seeds."""
    default_dir = ROOT / "section34_evening_metrics_20261219"
    path = Path(os.environ.get("HANWOO_EVENING_OUTPUT", str(default_dir))) / "per_seed_metrics.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_seed = {(int(row["seed"]), row["condition"]): float(row["macro_ap_pct"]) for row in rows}
    expected = {(seed, condition) for seed in SEEDS for condition in ("Test", "Additional test")}
    if set(by_seed) != expected:
        raise ValueError(f"Unexpected noon/evening Macro-AP seed set: {path}")
    noon = np.asarray([by_seed[seed, "Test"] for seed in SEEDS])
    evening = np.asarray([by_seed[seed, "Additional test"] for seed in SEEDS])
    differences = noon - evening
    test = paired_signflip(differences, "evening", "Macro-AP")
    if test["mode"] != "exact" or test["permutations"] != 2 ** len(SEEDS):
        raise AssertionError("Expected enumeration of all four-seed sign flips")
    return {
        "metric": "Macro-AP", "unit": "percentage points", "seeds": list(SEEDS),
        "interpretation": "Exploratory paired comparison across four matched seeds",
        "noon_by_seed": noon.tolist(), "evening_by_seed": evening.tolist(),
        "paired_difference_by_seed": differences.tolist(),
        "mean_paired_difference_pp": float(differences.mean()),
        "p_two_sided_exact_signflip_unadjusted": test["p"],
        "permutations": test["permutations"], "source": str(path),
    }


def main() -> None:
    data = load_data()
    cow = all_cow_tests(data)
    macro_f1 = macro_f1_cluster_tests(data)
    omni, process_pairs = process_tests(data)
    final_seed_pairs = seed_metric_pairs(data)
    evening = evening_cluster_test()
    evening_macro_ap = evening_macro_ap_exact_test()
    interaction = chunk_budget_interaction(data)
    output = {
        "analysis": "manuscript statistical procedures applied to experiment outputs",
        "seeds": list(SEEDS),
        "alpha": ALPHA,
        "cow_accuracy_permutations": MC,
        "cow_accuracy_bootstrap_resamples": 30_000,
        "cattle_level_accuracy_pairs": cow,
        "cattle_macro_f1_pairs": macro_f1,
        "seed_process_omnibus": omni,
        "seed_process_pairs": process_pairs,
        "seed_final_metric_pairs": final_seed_pairs,
        "evening": evening,
        "evening_macro_ap_exact": evening_macro_ap,
        "chunk_budget_interaction": interaction,
    }
    target = HERE / "results.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"saved {target}")
    for family in CONDITIONS:
        records = [r for r in omni if r["family"] == family]
        print(family, [(r["metric"], round(r["p_holm_two_metrics"], 6)) for r in records])
    print("cow significant", sum(r["significant_0_05"] for r in cow), "/", len(cow))
    print("macro-F1 cluster significant", sum(r["significant_0_05"] for r in macro_f1), "/", len(macro_f1))
    print("final-metric seed pairs significant", sum(r["significant_0_05"] for r in final_seed_pairs), "/", len(final_seed_pairs))
    print("evening Macro-F1", evening["mean_paired_drop_pp"], evening["p_cattle_cluster_swap_240000"])
    print("evening Macro-AP exact", evening_macro_ap["mean_paired_difference_pp"],
          evening_macro_ap["p_two_sided_exact_signflip_unadjusted"])
    print("chunk budget interaction", interaction["mean_cattle_change_pp"], interaction["p_raw_cattle_signflip"])


if __name__ == "__main__":
    main()
