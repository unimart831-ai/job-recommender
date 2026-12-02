"""Popularity, content, and collaborative rankers, plus a weighted hybrid.

Content text is TF-IDF over the allowed profile fields. Collaborative
factors come from TruncatedSVD on the training processes only. Popularity
is a time-decayed sum of those same processes. Hybrid weights are supplied
by the caller; this module does not invent a claim that they are optimal.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .signals import documents


def _minmax(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    lo = np.min(array)
    hi = np.max(array)
    if not np.isfinite(lo) or hi <= lo:
        return np.zeros_like(array)
    return (array - lo) / (hi - lo)


def _minmax_rows(matrix: np.ndarray) -> np.ndarray:
    lo = np.min(matrix, axis=1, keepdims=True)
    hi = np.max(matrix, axis=1, keepdims=True)
    span = hi - lo
    safe = np.where(span > 0, span, 1)
    scaled = (matrix - lo) / safe
    return np.where(span > 0, scaled, 0)


class CareerMatchModel:
    def __init__(self, config: dict | None = None):
        self.config = {
            "max_features": 8000,
            "min_df": 2,
            "svd_components": 32,
            "cf_min_processes": 2,
            "popularity_half_life_days": 365,
        }
        if config:
            self.config.update(config)
        self.weights = {"content": 0.5, "collaborative": 0.0, "popularity": 0.5}
        self.vectorizer = None
        self.feature_names = []
        self.job_ids = []
        self.job_index = {}
        self.candidate_ids = []
        self.candidate_index = {}
        self.job_vectors = None
        self.candidate_vectors = None
        self.popularity = None
        self.train_counts = None
        self.user_factors = None
        self.item_factors = None
        self.cf_index = {}
        self.seen = {}
        self.cutoff = None
        self.cf_note = ""

    def fit(self, candidates, jobs, interactions, cutoff):
        self.cutoff = str(pd_timestamp(cutoff))
        self.job_ids = jobs["job_id"].astype(str).tolist()
        self.job_index = {job_id: index for index, job_id in enumerate(self.job_ids)}
        self.candidate_ids = candidates["candidate_id"].astype(str).tolist()
        self.candidate_index = {candidate_id: index for index, candidate_id in enumerate(self.candidate_ids)}
        candidate_text = documents(candidates, "candidates")
        job_text = documents(jobs, "jobs")
        self.vectorizer = TfidfVectorizer(
            max_features=self.config["max_features"],
            ngram_range=(1, 2),
            min_df=self.config["min_df"],
            stop_words="english",
        )
        self.vectorizer.fit(pd_concat(candidate_text, job_text))
        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        self.job_vectors = self.vectorizer.transform(job_text)
        self.candidate_vectors = self.vectorizer.transform(candidate_text)
        self._fit_popularity(interactions, cutoff)
        self._fit_collaborative(interactions)
        self.seen = {}
        for candidate_id, job_id in zip(interactions["candidate_id"].astype(str), interactions["job_id"].astype(str)):
            index = self.job_index.get(job_id)
            if index is None:
                continue
            self.seen.setdefault(candidate_id, set()).add(index)
        return self

    def _fit_popularity(self, interactions, cutoff):
        counts = np.zeros(len(self.job_ids), dtype=np.float64)
        decayed = np.zeros(len(self.job_ids), dtype=np.float64)
        half_life = float(self.config["popularity_half_life_days"])
        events = interactions["event"]
        days = (cutoff - events).dt.days.clip(lower=0).to_numpy(dtype=float)
        decay = np.exp(-days / half_life)
        weights = interactions["weight"].to_numpy(dtype=float) * decay
        for job_id, weight, raw in zip(interactions["job_id"].astype(str), weights, interactions["weight"].to_numpy(dtype=float)):
            index = self.job_index.get(job_id)
            if index is None:
                continue
            decayed[index] += weight
            counts[index] += raw
        self.popularity = decayed
        self.train_counts = counts

    def _fit_collaborative(self, interactions):
        grouped = interactions.groupby(interactions["candidate_id"].astype(str)).size()
        eligible = set(grouped[grouped >= self.config["cf_min_processes"]].index.astype(str))
        subset = interactions[interactions["candidate_id"].astype(str).isin(eligible)]
        if subset.empty or subset["candidate_id"].nunique() < 2 or subset["job_id"].nunique() < 2:
            self.cf_note = "Collaborative factors were not estimated. Fewer than two candidates and two jobs had enough training processes."
            self.user_factors = np.zeros((0, 1))
            self.item_factors = np.zeros((len(self.job_ids), 1))
            self.cf_index = {}
            return
        cf_ids = sorted(eligible)
        cf_index = {candidate_id: index for index, candidate_id in enumerate(cf_ids)}
        rows, cols, data = [], [], []
        for candidate_id, job_id, weight in zip(subset["candidate_id"].astype(str), subset["job_id"].astype(str), subset["weight"]):
            job_index = self.job_index.get(job_id)
            user_index = cf_index.get(candidate_id)
            if job_index is None or user_index is None:
                continue
            rows.append(user_index)
            cols.append(job_index)
            data.append(float(weight))
        matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(cf_ids), len(self.job_ids)))
        components = min(self.config["svd_components"], min(matrix.shape) - 1)
        svd = TruncatedSVD(n_components=components, random_state=42)
        self.user_factors = svd.fit_transform(matrix)
        self.item_factors = svd.components_.T
        self.cf_index = cf_index
        self.cf_note = (
            f"TruncatedSVD with {components} factors. "
            f"Candidates need at least {self.config['cf_min_processes']} training processes. "
            f"{len(cf_ids):,} candidates and {int((matrix.getnnz(axis=0) > 0).sum()):,} jobs entered the factorisation."
        )

    def _mix(self, content, collab, popularity, has_cf: bool) -> np.ndarray:
        weights = self.weights
        content_n = _minmax(content)
        popularity_n = _minmax(popularity)
        if has_cf and collab is not None:
            collab_n = _minmax(collab)
            return (
                weights["content"] * content_n
                + weights["collaborative"] * collab_n
                + weights["popularity"] * popularity_n
            )
        content_weight = weights["content"]
        popularity_weight = weights["popularity"]
        if weights["collaborative"] > 0 and content_weight == 0 and popularity_weight == 0:
            return np.full_like(content_n, -np.inf)
        denom = content_weight + popularity_weight
        if denom <= 0:
            return content_n
        return (content_weight / denom) * content_n + (popularity_weight / denom) * popularity_n

    def _mask(self, scores, candidate_id=None, exclude_ids=()):
        masked = scores.copy()
        if candidate_id is not None:
            for index in self.seen.get(str(candidate_id), ()):
                masked[index] = -np.inf
        for job_id in exclude_ids:
            index = self.job_index.get(str(job_id))
            if index is not None:
                masked[index] = -np.inf
        return masked

    def rank_candidate(self, candidate_id: str, k: int = 10, explain: bool = False, exclude_ids=()):
        candidate_id = str(candidate_id)
        row = self.candidate_index.get(candidate_id)
        if row is None or self.job_vectors is None:
            return []
        user_vector = self.candidate_vectors[row]
        content = np.asarray(user_vector.dot(self.job_vectors.T).toarray()).ravel()
        collab = None
        has_cf = candidate_id in self.cf_index
        if has_cf:
            collab = self.user_factors[self.cf_index[candidate_id]] @ self.item_factors.T
        mixed = self._mask(self._mix(content, collab, self.popularity, has_cf), candidate_id, exclude_ids)
        return self._pack(mixed, content, collab, k, explain, user_vector=user_vector)

    def rank_text(self, text: str, k: int = 10, explain: bool = False, exclude_ids=()):
        if self.vectorizer is None or not str(text).strip():
            return []
        vector = self.vectorizer.transform([text])
        content = np.asarray(vector.dot(self.job_vectors.T).toarray()).ravel()
        mixed = self._mask(self._mix(content, None, self.popularity, False), None, exclude_ids)
        return self._pack(mixed, content, None, k, explain, user_vector=vector)

    def rank_many(self, candidate_ids, k: int = 10, hidden_indexes=()) -> dict:
        found = [str(candidate_id) for candidate_id in candidate_ids if str(candidate_id) in self.candidate_index]
        results = {candidate_id: [] for candidate_id in found}
        popularity_n = _minmax(self.popularity)
        for start in range(0, len(found), 400):
            batch = found[start:start + 400]
            rows = [self.candidate_index[candidate_id] for candidate_id in batch]
            content = self.candidate_vectors[rows].dot(self.job_vectors.T)
            content = content.toarray() if sparse.issparse(content) else np.asarray(content)
            content_n = _minmax_rows(content)
            collab = np.zeros_like(content_n)
            has_cf = []
            for index, candidate_id in enumerate(batch):
                cf_row = self.cf_index.get(candidate_id)
                has_cf.append(cf_row is not None)
                if cf_row is not None:
                    collab[index] = self.user_factors[cf_row] @ self.item_factors.T
            collab_n = _minmax_rows(collab)
            mixed = np.zeros_like(content_n)
            for index, candidate_id in enumerate(batch):
                if has_cf[index]:
                    mixed[index] = (
                        self.weights["content"] * content_n[index]
                        + self.weights["collaborative"] * collab_n[index]
                        + self.weights["popularity"] * popularity_n
                    )
                else:
                    mixed[index] = self._mix(content[index], None, self.popularity, False)
                mixed[index] = self._mask(mixed[index], candidate_id)
                if len(hidden_indexes):
                    mixed[index, list(hidden_indexes)] = -np.inf
            for index, candidate_id in enumerate(batch):
                results[candidate_id] = [item["job_id"] for item in self._pack(mixed[index], None, None, k, False)]
        return results

    def _pack(self, mixed, content, collab, k, explain, user_vector=None):
        if not np.isfinite(mixed).any():
            return []
        order = np.argsort(mixed)[::-1]
        packed = []
        popularity_n = _minmax(self.popularity)
        content_n = _minmax(content) if content is not None else None
        collab_n = _minmax(collab) if collab is not None else None
        for index in order:
            if not np.isfinite(mixed[index]):
                continue
            item = {"job_id": self.job_ids[index], "score": float(mixed[index])}
            if explain:
                terms = shared_terms(user_vector, self.job_vectors[index], self.feature_names)
                components = {
                    "content": float(content_n[index]) if content_n is not None else 0.0,
                    "collaborative": float(collab_n[index]) if collab_n is not None else 0.0,
                    "popularity": float(popularity_n[index]),
                }
                item["components"] = components
                item["terms"] = terms
                item["reason"] = reason_text(components, terms)
            packed.append(item)
            if len(packed) >= k:
                break
        return packed


def shared_terms(user_vector, job_vector, feature_names, limit=4) -> list[str]:
    if user_vector is None or job_vector is None:
        return []
    product = np.asarray(user_vector.multiply(job_vector).todense()).ravel()
    if not np.any(product > 0):
        return []
    chosen = np.argsort(product)[::-1][:limit]
    return [feature_names[index] for index in chosen if product[index] > 0]


def reason_text(components: dict, terms: list[str]) -> str:
    parts = []
    if terms:
        parts.append("Shared terms: " + ", ".join(terms))
    strongest = max(components, key=components.get)
    if components.get(strongest, 0) <= 0 and not terms:
        return "Ranked from the saved model."
    if strongest == "popularity" and components["popularity"] > 0:
        parts.append("Frequently present in recorded processes.")
    elif strongest == "collaborative" and components["collaborative"] > 0:
        parts.append("Candidates with a similar history also reached this vacancy.")
    elif strongest == "content" and not terms:
        parts.append("Profile wording is closer to this vacancy than to most others.")
    return " ".join(parts) if parts else "Ranked from the saved model."


def pd_timestamp(value):
    import pandas as pd
    return pd.Timestamp(value)


def pd_concat(left, right):
    import pandas as pd
    return pd.concat([left, right], ignore_index=True)
