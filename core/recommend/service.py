"""Load the saved model once and rank for a profile or a dataset candidate.

A Django account is never treated as a JTH candidate id. Platform profiles
are ranked from their own text, with popularity as the other signal.
"""
from __future__ import annotations

from pathlib import Path

from django.conf import settings

from .store import load_latest

_MODEL = None
_VERSION = None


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
    global _MODEL, _VERSION
    _MODEL = None
    _VERSION = None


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
    model = get_model()
    text = profile_text(profile)
    if model is None or not text:
        return []
    return model.rank_text(text, k=k, explain=True, exclude_ids=exclude_ids)


def recommend_candidate(candidate_id, k=10):
    model = get_model()
    if model is None:
        return []
    return model.rank_candidate(str(candidate_id), k=k, explain=True)
