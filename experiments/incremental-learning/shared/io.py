"""File, run-directory, and logging helpers shared by incremental experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT = Path(__file__).resolve().parents[2]

def read_csv(path: Path, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
    with path.open("r", encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))

def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fields or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        if names:
            writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def append_log(path: Path, message: str, echo: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    if echo:
        print(message, flush=True)

def run_key(cfg: Config) -> str:
    return f"{cfg.experiment}__{cfg.registration}__{cfg.method}__m{cfg.base_memory_per_id}__seed{cfg.seed}"

def paths_for(root: Path, key: str) -> dict[str, Path]:
    return {
        "config": root / "02_configs" / f"{key}.json",
        "log": root / "03_logs" / key / "train.log",
        "log_dir": root / "03_logs" / key,
        "ckpt": root / "04_checkpoints" / key,
        "manifest": root / "05_manifests" / key,
        "metrics": root / "06_metrics" / key,
    }

def ensure_layout(root: Path) -> None:
    for name in ("01_audit", "02_configs", "03_logs", "04_checkpoints", "05_manifests", "06_metrics", "07_excel", "08_csv"):
        (root / name).mkdir(parents=True, exist_ok=True)

def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None

def collect_rows(root: Path, filename: str) -> list[dict]:
    rows = []
    for path in sorted((root / "06_metrics").glob(f"*/{filename}")):
        if filename.endswith(".json"):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            rows.extend(read_csv(path))
    return rows
