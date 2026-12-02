"""Fast, idempotent catalogue loader for deploy startup (Railway / Docker).

If the Job table already has rows, exits immediately. Otherwise loads from
local processed/raw jobs.csv, or downloads only jobs.csv (2.3 MB) from
Zenodo record 21390581 and bulk-inserts all vacancies in ~2 seconds.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests
from django.conf import settings
from django.core.management.base import BaseCommand

from core.catalogue import cell, job_defaults
from core.models import Job

ZENODO_RECORD = "21390581"


def _load_jobs_frame() -> pd.DataFrame | None:
    for candidate in (
        Path(settings.PROCESSED_DIR) / "jobs.csv",
        Path(settings.BASE_DIR) / "data" / "jobs.csv",
    ):
        if candidate.is_file():
            return pd.read_csv(candidate, low_memory=False)
    try:
        meta = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=30)
        meta.raise_for_status()
        files = {item["key"]: item for item in meta.json().get("files", [])}
        if "jobs.csv" not in files:
            return None
        resp = requests.get(files["jobs.csv"]["links"]["self"], timeout=60)
        resp.raise_for_status()
        return pd.read_csv(io.BytesIO(resp.content), low_memory=False)
    except Exception as exc:
        print(f"bootstrap_jobs: could not download jobs.csv from Zenodo ({exc})")
        return None


class Command(BaseCommand):
    help = "Populate the Job catalogue automatically on deploy if the table is empty."

    def handle(self, *args, **options):
        existing = Job.objects.count()
        if existing > 0:
            self.stdout.write(f"Catalogue already populated ({existing:,} vacancies).")
            return
        frame = _load_jobs_frame()
        if frame is None or "job_id" not in frame.columns:
            self.stdout.write(self.style.WARNING("Skipping job bootstrap: jobs.csv unavailable."))
            return
        rows = []
        seen = set()
        for record in frame.to_dict("records"):
            source_id = cell(record, "job_id")[:120]
            if not source_id or source_id in seen:
                continue
            seen.add(source_id)
            rows.append(Job(source_id=source_id, **job_defaults(record)))
        Job.objects.bulk_create(rows, batch_size=1000, ignore_conflicts=True)
        self.stdout.write(self.style.SUCCESS(f"Bootstrapped {len(rows):,} vacancies into catalogue."))
