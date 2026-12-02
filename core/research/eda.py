"""Aggregate statistics and Plotly figures for the cleaned JTH tables.

Figures and the summary contain counts and distributions only. They do not
contain candidate identifiers or profile text.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from .schema import FUNNEL_STAGES, RARE_SKILL_SENTINEL

logger = logging.getLogger(__name__)

FIGURES = (
    "funnel_stages.html",
    "last_stage.html",
    "interactions_per_candidate.html",
    "interactions_per_job.html",
    "timeline.html",
    "job_categories.html",
    "missingness.html",
)

BRAND = "#123f3a"
ACCENT = "#147d78"


def load_processed(processed_dir: Path) -> dict[str, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    frames = {}
    for name in ("candidates", "jobs", "history"):
        path = processed_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Run python manage.py prepare_data first."
            )
        frames[name] = pd.read_csv(path, low_memory=False)
    history = frames["history"]
    for _, column in FUNNEL_STAGES:
        if column in history.columns:
            history[column] = pd.to_datetime(history[column], errors="coerce")
    if "end_of_process_date" in history.columns:
        history["end_of_process_date"] = pd.to_datetime(history["end_of_process_date"], errors="coerce")
    for table, column in (("candidates", "create_date"), ("jobs", "create_date")):
        if column in frames[table].columns:
            frames[table][column] = pd.to_datetime(frames[table][column], errors="coerce")
    return frames


def _describe_counts(series: pd.Series) -> dict:
    if series.empty:
        return {"min": 0, "p50": 0, "p90": 0, "max": 0, "mean": 0}
    return {
        "min": int(series.min()),
        "p50": float(series.quantile(0.5)),
        "p90": float(series.quantile(0.9)),
        "max": int(series.max()),
        "mean": float(series.mean()),
    }


def _token_counts(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype="int64")
    parts = series.fillna("").astype(str).str.split(";")
    tokens = []
    for values in parts:
        for value in values:
            token = value.strip()
            if token and token.lower() not in {"nan", "none"}:
                tokens.append(token)
    if not tokens:
        return pd.Series(dtype="int64")
    return pd.Series(tokens).value_counts()


def _missing_rates(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {column: None for column in frame.columns}
    return {column: round(float(frame[column].isna().mean()), 4) for column in frame.columns}


def _layout(fig, title):
    fig.update_layout(
        title=title,
        template="plotly_white",
        font_family="DM Sans",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=48, r=24, t=64, b=48),
    )
    return fig


def _write_figure(fig, path: Path) -> None:
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)


def _bar(labels, values, title, path: Path) -> None:
    figure = go.Figure(go.Bar(x=list(labels), y=list(values), marker_color=BRAND))
    _write_figure(_layout(figure, title), path)


def build_summary(frames: dict[str, pd.DataFrame]) -> dict:
    candidates = frames["candidates"]
    jobs = frames["jobs"]
    history = frames["history"]
    pair_frame = history[["candidate_id", "job_id"]].dropna() if len(history) else history
    unique_pairs = int(pair_frame.drop_duplicates().shape[0]) if len(pair_frame) else 0
    candidates_in_history = int(history["candidate_id"].nunique()) if len(history) else 0
    jobs_in_history = int(history["job_id"].nunique()) if len(history) else 0
    denominator = candidates_in_history * jobs_in_history
    density = (unique_pairs / denominator) if denominator else None
    known_candidates = set(candidates["candidate_id"].astype(str))
    known_jobs = set(jobs["job_id"].astype(str))
    orphan_candidates = int((~history["candidate_id"].astype(str).isin(known_candidates)).sum()) if len(history) else 0
    orphan_jobs = int((~history["job_id"].astype(str).isin(known_jobs)).sum()) if len(history) else 0

    per_candidate = history.groupby("candidate_id").size() if len(history) else pd.Series(dtype="int64")
    per_job = history.groupby("job_id").size() if len(history) else pd.Series(dtype="int64")

    stages = {}
    for label, column in FUNNEL_STAGES:
        stages[label] = int(history[column].notna().sum()) if column in history.columns else None
    offer_accepted = stages.get("offer_accepted") or 0
    processes = int(len(history))

    last_stage = {}
    if "last_stage_reached" in history.columns and len(history):
        last_stage = {str(key): int(value) for key, value in history["last_stage_reached"].fillna("(missing)").value_counts().items()}

    monthly = {}
    date_min = date_max = None
    if "end_of_process_date" in history.columns and history["end_of_process_date"].notna().any():
        dates = history["end_of_process_date"].dropna()
        date_min = dates.min().date().isoformat()
        date_max = dates.max().date().isoformat()
        counted = dates.dt.to_period("M").astype(str).value_counts().sort_index()
        monthly = {str(key): int(value) for key, value in counted.items()}

    skill_counts = _token_counts(candidates["skills"]) if "skills" in candidates.columns else pd.Series(dtype="int64")
    rare_skill_rows = 0
    if "skills" in candidates.columns and len(candidates):
        rare_skill_rows = int(candidates["skills"].fillna("").astype(str).str.contains(RARE_SKILL_SENTINEL, regex=False).sum())
    display_skills = skill_counts.drop(labels=[RARE_SKILL_SENTINEL], errors="ignore").head(15)
    category_counts = _token_counts(jobs["job_category"]) if "job_category" in jobs.columns else pd.Series(dtype="int64")

    duplicate_pairs = int(len(pair_frame) - unique_pairs) if len(pair_frame) else 0
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "definition": {
            "interaction": "One history row is one candidate-job recruitment process, not a click and not a hire.",
            "relevance": "job_offer_accepted_date is the only stage treated as an accepted offer. It is not used as a training label in this step.",
            "sparsity": "1 - unique (candidate_id, job_id) pairs / (distinct candidates in history x distinct jobs in history).",
        },
        "counts": {
            "candidates": int(len(candidates)),
            "jobs": int(len(jobs)),
            "processes": processes,
            "unique_candidates_in_history": candidates_in_history,
            "unique_jobs_in_history": jobs_in_history,
            "unique_pairs": unique_pairs,
            "repeated_pairs": duplicate_pairs,
            "orphan_candidate_rows": orphan_candidates,
            "orphan_job_rows": orphan_jobs,
            "candidates_with_no_history": int(len(candidates) - candidates["candidate_id"].astype(str).isin(set(history["candidate_id"].astype(str))).sum()) if len(candidates) else 0,
            "jobs_with_no_history": int(len(jobs) - jobs["job_id"].astype(str).isin(set(history["job_id"].astype(str))).sum()) if len(jobs) else 0,
        },
        "sparsity": {
            "unique_pairs": unique_pairs,
            "matrix_candidates": candidates_in_history,
            "matrix_jobs": jobs_in_history,
            "density": None if density is None else round(density, 8),
            "sparsity": None if density is None else round(1 - density, 8),
        },
        "stages": stages,
        "outcomes": {
            "processes": processes,
            "offer_proposed": stages.get("offer_proposed"),
            "offer_accepted": offer_accepted,
            "offer_accepted_share_of_processes": round(offer_accepted / processes, 4) if processes else None,
        },
        "last_stage_reached": last_stage,
        "interactions_per_candidate": _describe_counts(per_candidate),
        "interactions_per_job": _describe_counts(per_job),
        "temporal": {"start": date_min, "end": date_max, "monthly_end_of_process": monthly},
        "missing": {
            "candidates": _missing_rates(candidates),
            "jobs": _missing_rates(jobs),
            "history": _missing_rates(history),
        },
        "top_job_categories": [{"name": str(name), "count": int(count)} for name, count in category_counts.head(15).items()],
        "top_candidate_skills": [{"name": str(name), "count": int(count)} for name, count in display_skills.items()],
        "rare_skill_candidate_rows": rare_skill_rows,
        "figures": list(FIGURES),
    }


def write_figures(frames: dict[str, pd.DataFrame], summary: dict, figure_dir: Path) -> None:
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    history = frames["history"]
    jobs = frames["jobs"]
    candidates = frames["candidates"]

    stage_labels = [label for label, _ in FUNNEL_STAGES]
    stage_values = [summary["stages"].get(label) or 0 for label in stage_labels]
    _bar(stage_labels, stage_values, "Processes that reached each recruitment stage", figure_dir / "funnel_stages.html")

    last = summary["last_stage_reached"]
    _bar(list(last.keys()), list(last.values()), "Deepest recorded stage", figure_dir / "last_stage.html")

    per_candidate = history.groupby("candidate_id").size() if len(history) else pd.Series(dtype="float64")
    per_job = history.groupby("job_id").size() if len(history) else pd.Series(dtype="float64")
    for series, name, title in (
        (per_candidate, "interactions_per_candidate.html", "Recruitment processes per candidate"),
        (per_job, "interactions_per_job.html", "Recruitment processes per job"),
    ):
        figure = go.Figure(go.Histogram(x=series.tolist(), marker_color=ACCENT, nbinsx=30))
        _write_figure(_layout(figure, title), figure_dir / name)

    monthly = summary["temporal"]["monthly_end_of_process"]
    _bar(list(monthly.keys()), list(monthly.values()), "Processes by end-of-process month", figure_dir / "timeline.html")

    categories = summary["top_job_categories"]
    _bar(
        [item["name"] for item in categories],
        [item["count"] for item in categories],
        "Most frequent job categories",
        figure_dir / "job_categories.html",
    )

    missing_labels = []
    missing_values = []
    for table in ("candidates", "jobs", "history"):
        ranked = sorted(summary["missing"][table].items(), key=lambda item: (item[1] is None, -(item[1] or 0)))
        for column, rate in ranked[:8]:
            if rate:
                missing_labels.append(f"{table}.{column}")
                missing_values.append(round(rate * 100, 2))
    _bar(missing_labels, missing_values, "Highest missing-value rates (%)", figure_dir / "missingness.html")
    logger.info("Wrote %s figures to %s", len(FIGURES), figure_dir)
    # Silence unused-frame warnings if a table has no category column.
    _ = candidates
    _ = jobs


def run_eda(processed_dir, output_dir=None) -> dict:
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir or processed_dir)
    frames = load_processed(processed_dir)
    summary = build_summary(frames)
    log_path = processed_dir / "cleaning_log.json"
    if log_path.is_file():
        summary["fingerprint"] = json.loads(log_path.read_text(encoding="utf-8")).get("fingerprint")
    figure_dir = output_dir / "figures"
    write_figures(frames, summary, figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "eda_summary.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote EDA summary to %s", target)
    return summary
