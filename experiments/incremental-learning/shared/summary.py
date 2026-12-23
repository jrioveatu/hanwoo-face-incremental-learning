"""Summarize completed incremental runs into the original report files."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from shared.io import collect_rows, read_csv, write_json


def summarize(root: Path, *, plan_fn) -> None:
    """Collect completed run files and write the summary workbooks and tables."""
    plan = plan_fn
    import pandas as pd
    final_rows = collect_rows(root, "final_metrics.json")
    session_rows = collect_rows(root, "session_metrics.csv")
    task_rows = collect_rows(root, "task_matrix_long.csv")
    per_id_rows = []
    for path in sorted((root / "06_metrics").glob("*/session_*_per_id.csv")):
        key = path.parent.name
        cfg = json.loads((root / "02_configs" / f"{key}.json").read_text(encoding="utf-8"))
        session = int(path.stem.split("_")[1])
        for row in read_csv(path):
            row.update({"experiment": cfg["experiment"], "method": cfg["method"], "registration": cfg["registration"], "seed": cfg["seed"], "session": session})
            per_id_rows.append(row)
    registration_rows_all = []
    memory_rows_all = []
    for path in sorted((root / "05_manifests").glob("*/registration_manifest.csv")):
        registration_rows_all.extend(read_csv(path))
    for path in sorted((root / "05_manifests").glob("*/memory_manifest.csv")):
        memory_rows_all.extend(read_csv(path))

    final_df = pd.DataFrame(final_rows)
    session_df = pd.DataFrame(session_rows)
    task_df = pd.DataFrame(task_rows)
    per_id_df = pd.DataFrame(per_id_rows)
    registration_df = pd.DataFrame(registration_rows_all)
    memory_df = pd.DataFrame(memory_rows_all)
    config_df = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "02_configs").glob("*.json"))])
    tod_df = pd.read_csv(root / "06_metrics" / "time_of_day.csv", encoding="utf-8-sig")

    metric_cols = ["old_acc", "cumulative_new_acc", "all_acc", "macro_f1", "AIA", "BWT", "forgetting"]
    proposed = final_df[(final_df.experiment == "proposed")]
    random_runs = final_df[final_df.experiment == "registration_comparison"]
    registration_source = pd.concat([proposed, random_runs], ignore_index=True)
    registration_comp = registration_source[["registration", "seed"] + metric_cols].copy()
    reg_summary = registration_source.groupby("registration")[metric_cols].agg(["mean", "std"])
    reg_summary.columns = [f"{a}_{b}" for a, b in reg_summary.columns]
    reg_summary = reg_summary.reset_index()

    frozen = final_df[final_df.method == "frozen_prototype"]
    methods = pd.concat([proposed, final_df[final_df.experiment == "method_comparison"]], ignore_index=True)
    method_comp = methods[["method", "seed"] + metric_cols].copy()
    method_summary = methods.groupby("method")[metric_cols].agg(["mean", "std"])
    method_summary.columns = [f"{a}_{b}" for a, b in method_summary.columns]
    method_summary = method_summary.reset_index()

    memory_source = pd.concat([proposed, final_df[final_df.experiment == "memory_ablation"]], ignore_index=True)
    memory_comp = memory_source[["base_memory_per_id", "seed"] + metric_cols + ["memory_images", "memory_bytes", "total_time_sec", "peak_gpu_mb"]].copy()
    memory_summary = memory_source.groupby("base_memory_per_id")[metric_cols + ["memory_images", "memory_bytes", "total_time_sec", "peak_gpu_mb"]].agg(["mean", "std"])
    memory_summary.columns = [f"{a}_{b}" for a, b in memory_summary.columns]
    memory_summary = memory_summary.reset_index()

    proposed_sessions = session_df[session_df.experiment == "proposed"].copy()
    timing = session_df[[
        "experiment", "method", "registration", "seed", "session", "data_preparation_time_sec",
        "head_expansion_time_sec", "train_time_sec", "gallery_time_sec", "eval_time_sec",
        "session_time_sec", "peak_gpu_allocated_mb", "peak_gpu_reserved_mb", "memory_images",
        "memory_bytes", "gallery_embedding_count", "gallery_embedding_bytes", "checkpoint_bytes",
    ]].copy()
    final_summary = pd.concat([
        reg_summary.assign(comparison="registration"),
        method_summary.assign(comparison="method"),
        memory_summary.assign(comparison="memory"),
    ], ignore_index=True, sort=False)

    readme = pd.DataFrame([
        {"sheet": "README", "description": "sheet definitions; accuracy/F1/AIA/BWT/Forgetting are percentage points"},
        {"sheet": "config", "description": "one row per run configuration"},
        {"sheet": "run_summary", "description": "one row per experiment and seed, final session metrics"},
        {"sheet": "session_metrics", "description": "one row per experiment, seed, and session"},
        {"sheet": "task_matrix_long", "description": "task accuracy matrix in long format"},
        {"sheet": "per_id_metrics", "description": "per-ID RQ accuracy by session"},
        {"sheet": "registration_manifest", "description": "selected registration images"},
        {"sheet": "memory_manifest", "description": "memory images and bytes"},
        {"sheet": "registration_comparison", "description": "Random-3 vs Representative-3 seed results"},
        {"sheet": "method_comparison", "description": "Frozen/New-only/Distillation/Replay/Cumulative Joint"},
        {"sheet": "memory_ablation", "description": "old base memory 0/1/2/3/5 per ID"},
        {"sheet": "time_of_day", "description": "RQ main vs NTS additional evaluation; NTS is new 32 IDs only"},
        {"sheet": "timing_storage", "description": "session timing, GPU peak, and storage"},
        {"sheet": "final_summary", "description": "mean and std in separate numeric columns"},
    ])
    sheets = {
        "README": readme, "config": config_df, "run_summary": final_df,
        "session_metrics": session_df, "task_matrix_long": task_df, "per_id_metrics": per_id_df,
        "registration_manifest": registration_df, "memory_manifest": memory_df,
        "registration_comparison": pd.concat([registration_comp, reg_summary.assign(seed=np.nan)], ignore_index=True, sort=False),
        "method_comparison": pd.concat([method_comp, method_summary.assign(seed=np.nan)], ignore_index=True, sort=False),
        "memory_ablation": pd.concat([memory_comp, memory_summary.assign(seed=np.nan)], ignore_index=True, sort=False),
        "time_of_day": tod_df, "timing_storage": timing, "final_summary": final_summary,
    }
    excel_path = root / "07_excel" / "paper_incremental_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False, merge_cells=False)
    for name, frame in sheets.items():
        frame.to_csv(root / "08_csv" / f"{name}.csv", index=False, encoding="utf-8-sig")
    registration_comp.to_csv(root / "08_csv" / "origin_registration_comparison.csv", index=False, encoding="utf-8-sig")
    method_comp.to_csv(root / "08_csv" / "origin_method_comparison.csv", index=False, encoding="utf-8-sig")
    proposed_sessions[["method", "registration", "seed", "session", "old_acc", "current_new_acc", "cumulative_new_acc", "all_acc"]].to_csv(
        root / "08_csv" / "origin_session_curve.csv", index=False, encoding="utf-8-sig"
    )
    memory_comp.to_csv(root / "08_csv" / "origin_memory_ablation.csv", index=False, encoding="utf-8-sig")
    tod_df.to_csv(root / "08_csv" / "origin_time_of_day.csv", index=False, encoding="utf-8-sig")
    timing.to_csv(root / "08_csv" / "origin_timing_storage.csv", index=False, encoding="utf-8-sig")
    write_json(root / "06_metrics" / "completion.json", {
        "completed_at": datetime.now().isoformat(), "planned_runs": len(plan()),
        "completed_runs": len(final_df), "excel": str(excel_path),
    })
    print(f"[SUMMARY COMPLETE] {excel_path}", flush=True)
