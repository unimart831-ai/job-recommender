from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.catalogue import cell, job_defaults
from core.models import Job


class Command(BaseCommand):
    help = "Load JTH vacancies into the public catalogue. Titles come from category or the first skill."

    def handle(self, *args, **options):
        path = Path(settings.PROCESSED_DIR) / "jobs.csv"
        if not path.is_file():
            path = Path(settings.BASE_DIR) / "data" / "jobs.csv"
        if not path.is_file():
            raise CommandError("No jobs file. Run python download_data.py and python manage.py prepare_data first.")
        frame = pd.read_csv(path, low_memory=False)
        if "job_id" not in frame.columns:
            raise CommandError(f"{path} has no job_id column.")
        created = 0
        kept = 0
        for record in frame.to_dict("records"):
            source_id = cell(record, "job_id")[:120]
            if not source_id:
                continue
            _job, was_created = Job.objects.update_or_create(source_id=source_id, defaults=job_defaults(record))
            created += int(was_created)
            kept += 1
        self.stdout.write(self.style.SUCCESS(f"Catalogue rows written: {kept:,}. Newly created: {created:,}."))
