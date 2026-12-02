"""Save and load one trained CareerMatch model."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib


def save_run(model, report: dict, root) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = root / version
    folder.mkdir()
    joblib.dump(model, folder / "model.joblib")
    metadata = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "cutoff": report.get("cutoff"),
        "validation_cutoff": report.get("validation_cutoff"),
        "weights": report.get("weights"),
        "validation_grid": report.get("validation_grid"),
        "counts": report.get("counts"),
        "config": model.config,
        "cf_note": model.cf_note,
        "relevance": report.get("relevance"),
        "candidates": len(model.candidate_ids),
        "jobs": len(model.job_ids),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (folder / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "latest.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    return folder


def latest_folder(root) -> Path | None:
    root = Path(root)
    pointer = root / "latest.json"
    if not pointer.is_file():
        return None
    version = json.loads(pointer.read_text(encoding="utf-8")).get("version")
    folder = root / version
    if not (folder / "model.joblib").is_file():
        return None
    return folder


def load_latest(root):
    folder = latest_folder(root)
    if folder is None:
        return None
    return joblib.load(folder / "model.joblib")


def read_report(root) -> dict | None:
    folder = latest_folder(root)
    if folder is None:
        return None
    evaluation_path = folder / "evaluation.json"
    metadata_path = folder / "metadata.json"
    report = {}
    if metadata_path.is_file():
        report["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    if evaluation_path.is_file():
        report["evaluation"] = json.loads(evaluation_path.read_text(encoding="utf-8"))
    return report or None
