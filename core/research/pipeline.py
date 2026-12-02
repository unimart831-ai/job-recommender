"""Reproducible JTH loading and cleaning.

Raw files are read and fingerprinted. Cleaned tables are written under a
separate directory. Nothing in this module overwrites the source CSVs, and a
history row is never labelled as a successful hire.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .schema import (
    BOOL_COLUMNS,
    DATASET_ID,
    DATASET_VERSION,
    DATE_COLUMNS,
    DatasetSchemaError,
    ID_COLUMNS,
    LICENSE,
    NUMERIC_COLUMNS,
    OBSERVED_COLUMNS,
    RAW_FILES,
    REQUIRED_COLUMNS,
    ZENODO_DOI,
    ZENODO_RECORD,
)

logger = logging.getLogger(__name__)

BOOL_TRUE = {"true", "1", "yes", "y"}
BOOL_FALSE = {"false", "0", "no", "n"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_raw(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    files = {}
    missing = []
    for name in RAW_FILES:
        path = data_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    if missing:
        raise FileNotFoundError(
            "Missing JTH files: " + ", ".join(missing) + ". Run python download_data.py."
        )
    return {
        "dataset": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "zenodo_record": ZENODO_RECORD,
        "doi": ZENODO_DOI,
        "license": LICENSE,
        "files": files,
    }


def load_raw(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the three source files as strings so identifiers are not coerced."""
    data_dir = Path(data_dir)
    frames = {}
    for name in RAW_FILES:
        path = data_dir / name
        table = name.replace(".csv", "")
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run python download_data.py.")
        frames[table] = pd.read_csv(path, dtype=str, keep_default_na=True, na_values=["", "NA", "NaN", "null"])
        logger.info("Loaded %s with %s rows and %s columns", name, len(frames[table]), frames[table].shape[1])
    return frames


def validate_columns(frames: dict[str, pd.DataFrame]) -> list[dict]:
    notes = []
    for table, required in REQUIRED_COLUMNS.items():
        if table not in frames:
            raise DatasetSchemaError(f"Missing table {table}.")
        columns = list(frames[table].columns)
        missing = [column for column in required if column not in columns]
        if missing:
            raise DatasetSchemaError(
                f"{table} is missing required columns {missing}. Found: {columns}"
            )
        expected = set(OBSERVED_COLUMNS[table])
        extra = [column for column in columns if column not in expected]
        absent = [column for column in OBSERVED_COLUMNS[table] if column not in columns]
        if extra:
            notes.append({
                "table": table,
                "decision": "keep_unexpected_columns",
                "columns": extra,
                "detail": "Columns not in the verified JTH header list were kept and not used as model features.",
            })
        if absent:
            notes.append({
                "table": table,
                "decision": "expected_column_absent",
                "columns": absent,
                "detail": "A column from the verified full schema is absent. Downstream steps must tolerate it.",
            })
    return notes


def _strip_strings(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in cleaned.columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return cleaned


def _parse_dates(frame: pd.DataFrame, columns: list[str], table: str, decisions: list[dict]) -> pd.DataFrame:
    for column in columns:
        if column not in frame.columns:
            continue
        original = frame[column]
        parsed = pd.to_datetime(original, errors="coerce", format="mixed")
        invalid = int((original.notna() & parsed.isna()).sum())
        frame[column] = parsed
        if invalid:
            decisions.append({
                "table": table,
                "decision": "coerce_invalid_dates",
                "column": column,
                "count": invalid,
                "detail": "Values that are not dates were set to null. They were not imputed.",
            })
    return frame


def _parse_numbers(frame: pd.DataFrame, columns: list[str], table: str, decisions: list[dict]) -> pd.DataFrame:
    for column in columns:
        if column not in frame.columns:
            continue
        original = frame[column]
        parsed = pd.to_numeric(original, errors="coerce")
        invalid = int((original.notna() & parsed.isna()).sum())
        frame[column] = parsed
        if invalid:
            decisions.append({
                "table": table,
                "decision": "coerce_invalid_numbers",
                "column": column,
                "count": invalid,
                "detail": "Non-numeric values were set to null. They were not imputed.",
            })
    return frame


def _parse_bools(frame: pd.DataFrame, columns: list[str], table: str, decisions: list[dict]) -> pd.DataFrame:
    for column in columns:
        if column not in frame.columns:
            continue
        lowered = frame[column].astype("string").str.lower()
        mapped = pd.Series(pd.NA, index=frame.index, dtype="boolean")
        mapped = mapped.mask(lowered.isin(BOOL_TRUE), True)
        mapped = mapped.mask(lowered.isin(BOOL_FALSE), False)
        unknown = int((frame[column].notna() & mapped.isna()).sum())
        frame[column] = mapped
        if unknown:
            decisions.append({
                "table": table,
                "decision": "unrecognised_boolean",
                "column": column,
                "count": unknown,
                "detail": "Values other than true/false were set to null.",
            })
    return frame


def _drop_missing_ids(frame: pd.DataFrame, columns: list[str], table: str, decisions: list[dict]) -> pd.DataFrame:
    before = len(frame)
    mask = pd.Series(True, index=frame.index)
    for column in columns:
        if column in frame.columns:
            mask &= frame[column].notna()
    frame = frame.loc[mask].copy()
    dropped = before - len(frame)
    if dropped:
        decisions.append({
            "table": table,
            "decision": "drop_rows_missing_identifier",
            "count": dropped,
            "detail": f"Rows missing {columns} cannot be joined and were removed.",
        })
    return frame


def _drop_duplicate_ids(frame: pd.DataFrame, columns: list[str], table: str, decisions: list[dict]) -> pd.DataFrame:
    present = [column for column in columns if column in frame.columns]
    if not present:
        return frame
    duplicates = int(frame.duplicated(present).sum())
    if duplicates:
        frame = frame.drop_duplicates(present, keep="first")
        decisions.append({
            "table": table,
            "decision": "drop_duplicate_identifiers",
            "keys": present,
            "count": duplicates,
            "detail": "The first row for each identifier was kept.",
        })
    return frame


def clean_tables(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    decisions = validate_columns(frames)
    cleaned = {}
    for table, frame in frames.items():
        working = _strip_strings(frame)
        raw_rows = len(working)
        working = _drop_missing_ids(working, ID_COLUMNS[table], table, decisions)
        if table == "history":
            working = _drop_duplicate_ids(working, ["application_id"], table, decisions)
        else:
            working = _drop_duplicate_ids(working, ID_COLUMNS[table], table, decisions)
        working = _parse_dates(working, DATE_COLUMNS[table], table, decisions)
        working = _parse_numbers(working, NUMERIC_COLUMNS[table], table, decisions)
        working = _parse_bools(working, BOOL_COLUMNS[table], table, decisions)
        cleaned[table] = working.reset_index(drop=True)
        decisions.append({
            "table": table,
            "decision": "rows_retained",
            "raw_rows": raw_rows,
            "clean_rows": len(working),
            "detail": "Empty strings became null. No skill, salary, or stage was filled in.",
        })
    _record_orphans(cleaned, decisions)
    decisions.append({
        "table": "history",
        "decision": "do_not_treat_process_as_positive_label",
        "detail": (
            "Each history row is one candidate-job recruitment process. "
            "A non-null date means that stage was reached. "
            "Only job_offer_accepted_date marks an accepted offer. "
            "Other stages are not successful applications."
        ),
    })
    return cleaned, decisions


def _record_orphans(frames: dict[str, pd.DataFrame], decisions: list[dict]) -> None:
    history = frames["history"]
    known_candidates = set(frames["candidates"]["candidate_id"].dropna())
    known_jobs = set(frames["jobs"]["job_id"].dropna())
    orphan_candidates = int((~history["candidate_id"].isin(known_candidates)).sum()) if len(history) else 0
    orphan_jobs = int((~history["job_id"].isin(known_jobs)).sum()) if len(history) else 0
    decisions.append({
        "table": "history",
        "decision": "retain_orphan_processes",
        "orphan_candidate_rows": orphan_candidates,
        "orphan_job_rows": orphan_jobs,
        "detail": (
            "Processes whose candidate or job is absent from the profile tables were kept "
            "so the loss is visible. They cannot be used for content matching."
        ),
    })


def write_processed(frames: dict[str, pd.DataFrame], decisions: list[dict], fingerprint: dict, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for table, frame in frames.items():
        frame.to_csv(output_dir / f"{table}.csv", index=False)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fingerprint,
        "decisions": decisions,
        "note": "Processed tables are derived. Raw CSVs were not modified.",
    }
    log_path = output_dir / "cleaning_log.json"
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return log_path


def prepare_dataset(data_dir, output_dir) -> dict:
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    fingerprint = fingerprint_raw(data_dir)
    raw = load_raw(data_dir)
    raw_rows = {name: int(len(frame)) for name, frame in raw.items()}
    cleaned, decisions = clean_tables(raw)
    log_path = write_processed(cleaned, decisions, fingerprint, output_dir)
    logger.info("Wrote cleaned tables to %s", output_dir)
    return {
        "fingerprint": fingerprint,
        "rows_raw": raw_rows,
        "rows_clean": {name: int(len(frame)) for name, frame in cleaned.items()},
        "decisions": decisions,
        "output_dir": str(output_dir),
        "cleaning_log": str(log_path),
    }
