"""Ranking metrics for one ordered list and for a whole test set."""
from __future__ import annotations

import math

import numpy as np


def _dcg(gains) -> float:
    total = 0.0
    for index, gain in enumerate(gains):
        if gain:
            total += (2 ** gain - 1) / math.log2(index + 2)
    return total


def ndcg_at_k(ranked_ids, gains: dict, k: int) -> float:
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg <= 0:
        return 0.0
    return _dcg([gains.get(item, 0) for item in ranked_ids[:k]]) / idcg


def precision_at_k(ranked_ids, relevant: set, k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in relevant)
    return hits / k


def recall_at_k(ranked_ids, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in relevant)
    return hits / len(relevant)


def average_precision(ranked_ids, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for index, item in enumerate(ranked_ids[:k]):
        if item in relevant:
            hits += 1
            total += hits / (index + 1)
    return total / min(len(relevant), k)


def reciprocal_rank(ranked_ids, relevant: set) -> float:
    for index, item in enumerate(ranked_ids):
        if item in relevant:
            return 1 / (index + 1)
    return 0.0


def hit_rate(ranked_ids, relevant: set, k: int) -> float:
    return 1.0 if any(item in relevant for item in ranked_ids[:k]) else 0.0


def mean_metric(rows: list[dict], key: str) -> float | None:
    if not rows:
        return None
    return float(np.mean([row[key] for row in rows]))


def intra_list_diversity(recommendation_lists, job_vectors, job_index) -> float | None:
    scores = []
    for job_ids in recommendation_lists:
        rows = [job_index[job_id] for job_id in job_ids if job_id in job_index]
        if len(rows) < 2:
            continue
        matrix = job_vectors[rows]
        similarity = matrix.dot(matrix.T)
        if hasattr(similarity, "toarray"):
            similarity = similarity.toarray()
        upper = np.triu_indices(similarity.shape[0], 1)
        scores.append(float(np.mean(1 - similarity[upper])))
    if not scores:
        return None
    return round(float(np.mean(scores)), 6)


def coverage(recommendation_lists, catalogue_size: int) -> float | None:
    if catalogue_size <= 0:
        return None
    chosen = {job_id for jobs in recommendation_lists for job_id in jobs}
    return round(len(chosen) / catalogue_size, 6)


def novelty(recommendation_lists, train_counts, job_index) -> float | None:
    total = float(np.sum(train_counts))
    if total <= 0:
        return None
    probability = np.clip(train_counts / total, 1e-12, 1)
    information = -np.log2(probability)
    values = []
    for job_ids in recommendation_lists:
        indexes = [job_index[job_id] for job_id in job_ids if job_id in job_index]
        if indexes:
            values.append(float(np.mean(information[indexes])))
    if not values:
        return None
    return round(float(np.mean(values)), 6)


def popularity_percentile(recommendation_lists, train_counts, job_index) -> float | None:
    if len(train_counts) == 0:
        return None
    order = np.argsort(train_counts)
    percentile = np.empty(len(train_counts), dtype=float)
    percentile[order] = np.linspace(0, 1, len(train_counts))
    values = []
    for job_ids in recommendation_lists:
        indexes = [job_index[job_id] for job_id in job_ids if job_id in job_index]
        if indexes:
            values.append(float(np.mean(percentile[indexes])))
    if not values:
        return None
    return round(float(np.mean(values)), 6)


def summarise_rankings(rankings: list[dict], ks=(5, 10)) -> dict:
    """Each ranking is {ranked: [job_id], gains: {job_id: weight}}."""
    per_user = []
    for item in rankings:
        relevant = {job_id for job_id, gain in item["gains"].items() if gain > 0}
        if not relevant:
            continue
        row = {}
        for k in ks:
            row[f"precision@{k}"] = precision_at_k(item["ranked"], relevant, k)
            row[f"recall@{k}"] = recall_at_k(item["ranked"], relevant, k)
            row[f"ndcg@{k}"] = ndcg_at_k(item["ranked"], item["gains"], k)
            row[f"map@{k}"] = average_precision(item["ranked"], relevant, k)
        row["mrr"] = reciprocal_rank(item["ranked"], relevant)
        row["hit_rate@10"] = hit_rate(item["ranked"], relevant, 10)
        per_user.append(row)
    summary = {"users": len(per_user)}
    if not per_user:
        return summary
    for key in per_user[0]:
        summary[key] = round(mean_metric(per_user, key), 6)
    return summary
