"""Load the saved model once and rank for a profile or a dataset candidate.

A Django account is never treated as a JTH candidate id. Platform profiles
are ranked from their own text. If no joblib artifact is on disk (for example
in a stateless cloud deployment), a lightweight TF-IDF index over the active
Job catalogue is built once in memory so live dashboard ranking still works.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from django.conf import settings
from sklearn.feature_extraction.text import TfidfVectorizer

from .model import reason_text, shared_terms
from .store import load_latest

_MODEL = None
_VERSION = None
_LIVE_INDEX = None
_LIVE_COUNT = None


def artifact_root() -> Path:
    return Path(getattr(settings, "ARTIFACTS_DIR", Path(settings.BASE_DIR) / "artifacts" / "recommender"))


def get_model():
    global _MODEL, _VERSION
    from .store import latest_folder
    folder = latest_folder(artifact_root())
    version = folder.name if folder is not None else ""
    if version != _VERSION:
        _MODEL = load_latest(artifact_root()) if folder is not None else None
        _VERSION = version
    return _MODEL


def clear_model_cache():
    global _MODEL, _VERSION, _LIVE_INDEX, _LIVE_COUNT
    _MODEL = None
    _VERSION = None
    _LIVE_INDEX = None
    _LIVE_COUNT = None


def _get_live_catalogue_index():
    """Fallback TF-IDF index built from active Job rows when model.joblib is absent."""
    global _LIVE_INDEX, _LIVE_COUNT
    from core.models import Job

    count = Job.objects.filter(is_active=True).count()
    if count == 0:
        return None
    if _LIVE_INDEX is not None and _LIVE_COUNT == count:
        return _LIVE_INDEX

    rows = list(Job.objects.filter(is_active=True).values_list("source_id", "title", "skills", "description"))
    job_ids = [str(r[0]) for r in rows]
    docs = [f"{r[1]} {r[2]} {r[3]}".lower() for r in rows]
    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2 if len(docs) >= 5 else 1, stop_words="english")
    matrix = vectorizer.fit_transform(docs)
    _LIVE_INDEX = {
        "job_ids": job_ids,
        "job_index": {jid: idx for idx, jid in enumerate(job_ids)},
        "vectorizer": vectorizer,
        "feature_names": vectorizer.get_feature_names_out().tolist(),
        "matrix": matrix,
    }
    _LIVE_COUNT = count
    return _LIVE_INDEX


def _rank_live_catalogue(text: str, k: int, exclude_ids=()):
    index = _get_live_catalogue_index()
    if index is None:
        return []
    vec = index["vectorizer"].transform([text.lower()])
    scores = np.asarray(vec.dot(index["matrix"].T).toarray()).ravel()
    for jid in exclude_ids:
        pos = index["job_index"].get(str(jid))
        if pos is not None:
            scores[pos] = -np.inf
    if not np.isfinite(scores).any():
        return []
    order = np.argsort(scores)[::-1]
    out = []
    for pos in order:
        if not np.isfinite(scores[pos]) or scores[pos] <= 0:
            continue
        terms = shared_terms(vec, index["matrix"][pos], index["feature_names"])
        components = {"content": float(scores[pos]), "collaborative": 0.0, "popularity": 0.0}
        out.append({
            "job_id": index["job_ids"][pos],
            "score": float(scores[pos]),
            "terms": terms,
            "reason": reason_text(components, terms),
        })
        if len(out) >= k:
            break
    return out


def profile_text(profile) -> str:
    parts = [
        getattr(profile, "headline", ""),
        getattr(profile, "skills", ""),
        getattr(profile, "education", ""),
        getattr(profile, "experience", ""),
        getattr(profile, "bio", ""),
    ]
    return " ".join(part.strip() for part in parts if part and part.strip())


def recommend_profile(profile, k=6, exclude_ids=()):
    text = profile_text(profile)
    if not text:
        return []
    model = get_model()
    if model is not None:
        return model.rank_text(text, k=k, explain=True, exclude_ids=exclude_ids)
    return _rank_live_catalogue(text, k=k, exclude_ids=exclude_ids)


def recommend_candidate(candidate_id, k=10):
    model = get_model()
    if model is None:
        return []
    return model.rank_candidate(str(candidate_id), k=k, explain=True)
