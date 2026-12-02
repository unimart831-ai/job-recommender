"""Turn cleaned JTH tables into text and interaction weights.

Content text uses only the columns listed in schema.content_columns.
Salary, sex, nationality, age, postcode, and source never enter it.
A history row is one recruitment process. The weight records how far it
got. It is not a hire unless the offer was accepted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.research.schema import FUNNEL_STAGES, content_columns

STAGE_DATE_WEIGHT = {
    "spontaneous_application_date": 1,
    "shortlist_date": 1,
    "qualification_date": 1,
    "resume_sent_to_company_date": 2,
    "1st_interview_date": 3,
    "2nd_interview_date": 3,
    "3rd_interview_date": 3,
    "4th_interview_date": 3,
    "job_offer_proposed_date": 4,
    "job_offer_accepted_date": 5,
}

LAST_STAGE_WEIGHT = {
    "application made": 1,
    "shortlist": 1,
    "qualification": 1,
    "resume sent": 2,
    "1st interview": 3,
    "2nd interview": 3,
    "3rd interview": 3,
    "4th interview": 3,
    "offer received": 4,
    "offer accepted": 5,
}

SENTINELS = ("_rare_skill_", "_rare_job_category_", "_rare_nationality_")


def documents(frame: pd.DataFrame, table: str) -> pd.Series:
    pieces = []
    for column in content_columns(table):
        if column not in frame.columns:
            continue
        pieces.append(frame[column].fillna("").astype(str))
    if not pieces:
        return pd.Series([""] * len(frame), index=frame.index)
    text = pieces[0]
    for piece in pieces[1:]:
        text = text + " " + piece
    for sentinel in SENTINELS:
        text = text.str.replace(sentinel, " ", regex=False)
    text = text.str.replace(";", " ", regex=False)
    text = text.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    return text


def interaction_table(history: pd.DataFrame) -> pd.DataFrame:
    frame = history.copy()
    frame["candidate_id"] = frame["candidate_id"].astype(str)
    frame["job_id"] = frame["job_id"].astype(str)
    dates = {}
    for _, column in FUNNEL_STAGES:
        if column in frame.columns:
            dates[column] = pd.to_datetime(frame[column], errors="coerce")
        else:
            dates[column] = pd.Series(pd.NaT, index=frame.index)
    date_frame = pd.DataFrame(dates)
    end = pd.to_datetime(frame["end_of_process_date"], errors="coerce") if "end_of_process_date" in frame.columns else pd.Series(pd.NaT, index=frame.index)
    event = pd.concat([date_frame.max(axis=1), end], axis=1).max(axis=1)
    weight = np.ones(len(frame), dtype=float)
    for column, stage_weight in STAGE_DATE_WEIGHT.items():
        present = date_frame[column].notna().to_numpy()
        weight = np.maximum(weight, np.where(present, stage_weight, 0))
    if "last_stage_reached" in frame.columns:
        labels = frame["last_stage_reached"].fillna("").astype(str).str.strip().str.lower()
        mapped = labels.map(LAST_STAGE_WEIGHT).fillna(0).to_numpy(dtype=float)
        weight = np.maximum(weight, mapped)
    out = pd.DataFrame({
        "candidate_id": frame["candidate_id"].to_numpy(),
        "job_id": frame["job_id"].to_numpy(),
        "event": event.to_numpy(),
        "weight": weight,
    })
    out = out.dropna(subset=["candidate_id", "job_id", "event"])
    out = out[(out["candidate_id"] != "") & (out["candidate_id"] != "nan") & (out["job_id"] != "") & (out["job_id"] != "nan")]
    out = out.groupby(["candidate_id", "job_id"], as_index=False).agg(event=("event", "max"), weight=("weight", "max"))
    return out
