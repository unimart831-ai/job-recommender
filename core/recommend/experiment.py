"""Train on earlier JTH processes and score later ones.

The cutoff is the 80th percentile of process dates. The last fifth of the
earlier period is a validation slice used only to pick hybrid weights.
Profiles are static, so TF-IDF may use the whole catalogue. Interaction
counts, factors, and popularity use training processes only.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from core.research.schema import FUNNEL_STAGES, content_columns

from .metrics import coverage, intra_list_diversity, novelty, popularity_percentile, summarise_rankings
from .model import CareerMatchModel
from .signals import interaction_table

logger = logging.getLogger(__name__)

RELEVANCE = (
    "A held-out job is relevant when the candidate has a recruitment process "
    "with that job on or after the cutoff and no earlier process with the same job. "
    "NDCG uses the stage weight as the gain: 1 for an application, shortlist, or "
    "qualification, 2 when a resume was sent, 3 for an interview, 4 for an offer, "
    "and 5 only when the offer was accepted. Precision and recall treat any positive "
    "gain as relevant. An ordinary process is not counted as a hire."
)


def _columns(table, extras):
    allowed = set(content_columns(table)) | set(extras)
    return lambda name: name in allowed


def load_tables(processed_dir):
    processed_dir = Path(processed_dir)
    history_cols = ["candidate_id", "job_id", "end_of_process_date", "last_stage_reached"]
    history_cols += [column for _, column in FUNNEL_STAGES]
    candidates = pd.read_csv(processed_dir / "candidates.csv", usecols=_columns("candidates", ["candidate_id"]), low_memory=False)
    jobs = pd.read_csv(processed_dir / "jobs.csv", usecols=_columns("jobs", ["job_id", "create_date"]), low_memory=False)
    history = pd.read_csv(processed_dir / "history.csv", usecols=lambda name: name in history_cols, low_memory=False)
    candidates["candidate_id"] = candidates["candidate_id"].astype(str)
    jobs["job_id"] = jobs["job_id"].astype(str)
    jobs = jobs.drop_duplicates("job_id")
    candidates = candidates.drop_duplicates("candidate_id")
    return candidates, jobs, interaction_table(history)


def split_processes(interactions: pd.DataFrame):
    dated = interactions.dropna(subset=["event"]).sort_values("event")
    if dated.empty:
        raise ValueError("History has no usable dates, so a temporal split is not possible.")
    cutoff = dated["event"].quantile(0.8)
    earlier = dated[dated["event"] < cutoff]
    test = dated[dated["event"] >= cutoff]
    validation_cutoff = earlier["event"].quantile(0.8)
    train = earlier[earlier["event"] < validation_cutoff]
    validation = earlier[earlier["event"] >= validation_cutoff]
    test = _drop_seen(test, earlier)
    validation = _drop_seen(validation, train)
    return train, validation, test, earlier, pd.Timestamp(cutoff), pd.Timestamp(validation_cutoff)


def _drop_seen(later, earlier):
    seen = earlier[["candidate_id", "job_id"]].drop_duplicates().assign(_seen=1)
    merged = later.merge(seen, on=["candidate_id", "job_id"], how="left")
    return merged[merged["_seen"].isna()].drop(columns="_seen")


def weight_grid():
    grid = []
    for content in (0, 0.25, 0.5, 0.75, 1):
        for collaborative in (0, 0.25, 0.5, 0.75, 1):
            popularity = round(1 - content - collaborative, 2)
            if popularity < 0:
                continue
            grid.append({"content": content, "collaborative": collaborative, "popularity": popularity})
    return grid


def _gains(pairs: pd.DataFrame) -> dict:
    grouped = {}
    for candidate_id, job_id, weight in zip(pairs["candidate_id"].astype(str), pairs["job_id"].astype(str), pairs["weight"]):
        bucket = grouped.setdefault(candidate_id, {})
        bucket[job_id] = max(bucket.get(job_id, 0), float(weight))
    return grouped


def _hidden_jobs(model, jobs, cutoff):
    if "create_date" not in jobs.columns:
        return []
    created = pd.to_datetime(jobs["create_date"], errors="coerce")
    hidden = []
    for job_id, created_at in zip(jobs["job_id"].astype(str), created):
        if pd.notna(created_at) and created_at > cutoff:
            index = model.job_index.get(job_id)
            if index is not None:
                hidden.append(index)
    return hidden


def _evaluate(model, pairs, hidden, users=None):
    gains = _gains(pairs)
    chosen = [candidate_id for candidate_id in gains if candidate_id in model.candidate_index]
    if users is not None:
        allowed = set(users)
        chosen = [candidate_id for candidate_id in chosen if candidate_id in allowed]
    ranked = model.rank_many(chosen, k=10, hidden_indexes=hidden)
    rankings = [{"ranked": ranked.get(candidate_id, []), "gains": gains[candidate_id]} for candidate_id in chosen]
    return summarise_rankings(rankings), ranked


def _beyond(model, ranked):
    lists = [jobs for jobs in ranked.values() if jobs]
    return {
        "intra_list_diversity": intra_list_diversity(lists, model.job_vectors, model.job_index),
        "catalog_coverage": coverage(lists, len(model.job_ids)),
        "novelty": novelty(lists, model.train_counts, model.job_index),
        "popularity_percentile": popularity_percentile(lists, model.train_counts, model.job_index),
        "notes": {
            "intra_list_diversity": "Mean pairwise distance between the top-10 vacancies, using 1 minus TF-IDF cosine.",
            "catalog_coverage": "Distinct top-10 vacancies divided by the number of vacancies in the catalogue.",
            "novelty": "Mean self-information of the top-10 vacancies. Higher means less concentrated on frequent processes.",
            "popularity_percentile": "0 is the least recorded vacancy in training and 1 is the most recorded. 0.5 would match the catalogue average.",
        },
    }


def run_experiment(processed_dir, config=None, log=None) -> tuple[CareerMatchModel, dict]:
    def say(message):
        logger.info(message)
        if log:
            log(message)

    candidates, jobs, interactions = load_tables(processed_dir)
    train, validation, test, earlier, cutoff, validation_cutoff = split_processes(interactions)
    say(f"Split at {cutoff.date()}. Train {len(train):,}, validation {len(validation):,}, test {len(test):,}.")
    selector = CareerMatchModel(config)
    selector.fit(candidates, jobs, train, validation_cutoff)
    hidden_validation = _hidden_jobs(selector, jobs, validation_cutoff)
    grid = []
    best = None
    for weights in weight_grid():
        selector.weights = weights
        metrics, _ranked = _evaluate(selector, validation, hidden_validation)
        row = dict(weights)
        row["ndcg@10"] = metrics.get("ndcg@10")
        row["users"] = metrics.get("users", 0)
        grid.append(row)
        say(
            "Validation "
            f"content {weights['content']}, collaborative {weights['collaborative']}, popularity {weights['popularity']}: "
            f"NDCG@10 {row['ndcg@10']} over {row['users']} candidates"
        )
        score = row["ndcg@10"] if row["ndcg@10"] is not None else -1
        if best is None or score > best[0]:
            best = (score, weights)
    fallback = best is None or best[0] < 0
    if fallback:
        chosen = {"content": 0.5, "collaborative": 0.0, "popularity": 0.5}
        say("Validation NDCG@10 was empty, so the mix falls back to content 0.5 and popularity 0.5.")
    else:
        chosen = best[1]
        say(f"Chosen weights: {chosen}")
    model = CareerMatchModel(config)
    model.weights = chosen
    model.fit(candidates, jobs, earlier, cutoff)
    hidden_test = _hidden_jobs(model, jobs, cutoff)
    comparison = {}
    hybrid_ranked = {}
    for name, weights in (
        ("popularity", {"content": 0, "collaborative": 0, "popularity": 1}),
        ("content", {"content": 1, "collaborative": 0, "popularity": 0}),
        ("collaborative", {"content": 0, "collaborative": 1, "popularity": 0}),
        ("hybrid", chosen),
    ):
        model.weights = dict(weights)
        users = None
        if name == "collaborative":
            users = list(model.cf_index)
        metrics, ranked = _evaluate(model, test, hidden_test, users=users)
        comparison[name] = metrics
        say(
            f"Test {name}: users {metrics.get('users', 0)}, "
            f"P@10 {metrics.get('precision@10')}, R@10 {metrics.get('recall@10')}, NDCG@10 {metrics.get('ndcg@10')}"
        )
        if name == "hybrid":
            hybrid_ranked = ranked
    model.weights = dict(chosen)
    cold_users = [candidate_id for candidate_id in _gains(test) if candidate_id not in model.cf_index]
    cold_metrics, _cold_ranked = _evaluate(model, test, hidden_test, users=cold_users)
    report = {
        "relevance": RELEVANCE,
        "cutoff": cutoff.isoformat(),
        "validation_cutoff": validation_cutoff.isoformat(),
        "counts": {
            "train_processes": int(len(train)),
            "validation_processes": int(len(validation)),
            "earlier_processes": int(len(earlier)),
            "test_processes": int(len(test)),
        },
        "weights": chosen,
        "weight_fallback": fallback,
        "validation_grid": grid,
        "comparison": comparison,
        "cold_start": cold_metrics,
        "beyond_accuracy": _beyond(model, hybrid_ranked),
        "cf_note": model.cf_note,
    }
    return model, report
