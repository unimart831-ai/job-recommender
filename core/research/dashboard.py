"""Context for the data sections of /research/, built from eda_summary.json.

Charts are passed as label/value series and drawn client-side with Plotly.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .schema import CITATION, FUNNEL_STAGES, LICENSE, ZENODO_DOI, ZENODO_RECORD

STAGE_TITLES = {
    "spontaneous_application": "Spontaneous application",
    "shortlist": "Shortlist",
    "qualification": "Qualification",
    "resume_sent_to_company": "CV sent to company",
    "interview_1": "Interview 1",
    "interview_2": "Interview 2",
    "interview_3": "Interview 3",
    "interview_4": "Interview 4",
    "offer_proposed": "Offer proposed",
    "offer_accepted": "Offer accepted",
}


def _plain(value):
    if value is None:
        return "—"
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value)


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "—"
    if isinstance(value, int) or (isinstance(value, float) and value == int(value) and abs(value) >= 1):
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def _per_candidate_bins(summary: dict, processed_dir: Path):
    path = Path(processed_dir) / "history.csv"
    if path.is_file():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if "candidate_id" in header:
            sizes = pd.read_csv(path, usecols=["candidate_id"]).groupby("candidate_id").size()
            edges = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4–5"), (6, 10, "6–10"), (11, 20, "11–20"), (21, 10**9, "21+")]
            return {
                "labels": [label for _, _, label in edges],
                "values": [int(((sizes >= lo) & (sizes <= hi)).sum()) for lo, hi, _ in edges],
            }
    cached = summary.get("per_candidate_bins")
    if isinstance(cached, dict) and cached.get("labels") and cached.get("values"):
        return cached
    return None


def _charts(summary, processed_dir: Path):
    charts = []
    counts = summary.get("counts") or {}
    outcomes = summary.get("outcomes") or {}

    stages = summary.get("stages") or {}
    if any(stages.get(key) is not None for key, _ in FUNNEL_STAGES):
        accepted = outcomes.get("offer_accepted")
        share = outcomes.get("offer_accepted_share_of_processes")
        share_txt = f" ({share:.1%})" if isinstance(share, float) else ""
        charts.append({
            "id": "chart-funnel",
            "title": "Recruitment funnel",
            "caption": (
                f"Processes reaching each stage (non-exclusive). {_fmt(accepted)} of "
                f"{_fmt(counts.get('processes'))} processes{share_txt} end in an accepted offer; "
                "stage depth is used as graded implicit feedback."
            ),
            "kind": "bar",
            "horizontal": True,
            "labels": [STAGE_TITLES[key] for key, _ in FUNNEL_STAGES],
            "values": [int(stages.get(key) or 0) for key, _ in FUNNEL_STAGES],
        })

    monthly = (summary.get("temporal") or {}).get("monthly_end_of_process") or {}
    if monthly:
        end_missing = ((summary.get("missing") or {}).get("history") or {}).get("end_of_process_date")
        coverage = f" Only {1 - end_missing:.0%} of processes carry this date." if isinstance(end_missing, float) else ""
        charts.append({
            "id": "chart-time",
            "title": "Processes by month",
            "caption": (
                "Count by end-of-process month. Volume is non-stationary and concentrated after 2024, "
                f"so evaluation uses a chronological split rather than a random one.{coverage}"
            ),
            "kind": "line",
            "horizontal": False,
            "labels": list(monthly.keys()),
            "values": [int(v) for v in monthly.values()],
        })

    missing = summary.get("missing") or {}
    pairs = [
        (f"{table}.{column}", round(float(rate) * 100, 1))
        for table, columns in missing.items()
        for column, rate in (columns or {}).items()
        if rate
    ]
    pairs.sort(key=lambda item: -item[1])
    if pairs:
        top = pairs[:10]
        charts.append({
            "id": "chart-missing",
            "title": "Missing rate by column (%)",
            "caption": (
                "Top 10 columns by share of null values. Salary and experience fields are mostly empty "
                "while skill fields are near-complete, which favours text features over structured ones. "
                "No values were imputed."
            ),
            "kind": "bar",
            "horizontal": True,
            "labels": [name for name, _ in top],
            "values": [value for _, value in top],
        })

    bins = _per_candidate_bins(summary, processed_dir)
    if bins and any(bins["values"]):
        stats = summary.get("interactions_per_candidate") or {}
        charts.append({
            "id": "chart-per-candidate",
            "title": "Processes per candidate",
            "caption": (
                f"Candidates with at least one process. Median {_plain(stats.get('p50'))}, "
                f"p90 {_plain(stats.get('p90'))}, max {_plain(stats.get('max'))}; a further "
                f"{_fmt(counts.get('candidates_with_no_history'))} candidates have none. "
                "Collaborative filtering needs ≥ 2 training processes per user."
            ),
            "kind": "bar",
            "horizontal": False,
            "labels": bins["labels"],
            "values": bins["values"],
        })

    for chart in charts:
        chart["height"] = max(260, 28 * len(chart["labels"]) + 40) if chart["horizontal"] else 280
    return charts


def _source(summary):
    fingerprint = summary.get("fingerprint") or {}
    return {
        "dataset": fingerprint.get("dataset") or "JTH",
        "version": fingerprint.get("dataset_version") or "1.1",
        "record": fingerprint.get("zenodo_record") or ZENODO_RECORD,
        "doi": fingerprint.get("doi") or ZENODO_DOI,
        "license": fingerprint.get("license") or LICENSE,
        "citation": CITATION,
        "generated_at": (summary.get("generated_at") or "")[:10],
        "files": [
            {"name": name, "bytes": _fmt(meta.get("bytes")), "sha256": (meta.get("sha256") or "")[:16]}
            for name, meta in (fingerprint.get("files") or {}).items()
        ],
    }


def build_dashboard(summary: dict, processed_dir) -> dict:
    counts = summary.get("counts") or {}
    outcomes = summary.get("outcomes") or {}
    temporal = summary.get("temporal") or {}
    sparsity = (summary.get("sparsity") or {}).get("sparsity")
    share = outcomes.get("offer_accepted_share_of_processes")

    kpis = [
        {"value": _fmt(counts.get("candidates")), "label": "Candidates",
         "note": f"{_fmt(counts.get('candidates_with_no_history'))} with no history"},
        {"value": _fmt(counts.get("jobs")), "label": "Vacancies",
         "note": f"{_fmt(counts.get('jobs_with_no_history'))} with no applications"},
        {"value": _fmt(counts.get("processes")), "label": "Processes",
         "note": f"{_fmt(outcomes.get('offer_accepted'))} accepted offers"
                 + (f" ({share:.2%})" if isinstance(share, float) else "")},
        {"value": f"{sparsity:.2%}" if isinstance(sparsity, float) else "—", "label": "Matrix sparsity",
         "note": f"Only {_fmt(counts.get('unique_pairs'))} candidate–job pairs have history"},
    ]

    tables = [
        ("candidates.csv", _fmt(counts.get("candidates")),
         "Anonymised candidate profiles (skills, experience, seniority, languages, diploma)."),
        ("jobs.csv", _fmt(counts.get("jobs")),
         "Vacancy records (role category, required skills, contract type, seniority)."),
        ("history.csv", _fmt(counts.get("processes")),
         f"Recruitment processes from {temporal.get('start') or '—'} to {temporal.get('end') or '—'}, with dates for each funnel stage reached."),
    ]

    transformations = [
        ("Clean & parse", "pipeline.py",
         "Standardises types, converts blanks to null without guessing missing values, and verifies raw file hashes."),
        ("Privacy filter", "schema.py",
         "Keeps only job-relevant text fields and drops demographic, salary, postcode, and placeholder columns."),
        ("Stage weights", "signals.py",
         "Scores each process by deepest stage reached (1 application → 5 accepted offer), keeping the latest date."),
        ("Job catalogue", "import_jobs",
         "Imports vacancies into Django using role category (or first skill) as the public title."),
    ]

    features = {
        "included": "skills, llm_hard_skills, llm_soft_skills, llm_programming_languages, llm_tools_technologies, "
                    "llm_certifications, job_category, expertise_area, llm_seniority_level, "
                    "llm_languages_spoken, llm_highest_diploma, contract_type, years_experience",
        "excluded": "llm_sex, llm_age_bucket, llm_nationality, actual_salary, actual_daily_salary, "
                    "llm_estimated_salary_eur_per_year, salary, daily_rate, zipcode, source, llm_hobbies, "
                    "llm_values, llm_company_values, application_source",
    }

    return {
        "ready": True,
        "kpis": kpis,
        "tables": tables,
        "transformations": transformations,
        "features": features,
        "charts": _charts(summary, processed_dir),
        "source": _source(summary),
    }
