from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.research.eda import run_eda


class Command(BaseCommand):
    help = "Compute dataset statistics and Plotly figures from the cleaned JTH tables."

    def add_arguments(self, parser):
        parser.add_argument("--processed-dir", default=str(Path(settings.PROCESSED_DIR)))

    def handle(self, *args, **options):
        try:
            summary = run_eda(options["processed_dir"])
        except FileNotFoundError as exc:
            raise CommandError(str(exc)) from exc
        counts = summary["counts"]
        sparsity = summary["sparsity"]["sparsity"]
        self.stdout.write(self.style.SUCCESS("Exploratory summary written."))
        self.stdout.write(
            f"candidates={counts['candidates']:,} jobs={counts['jobs']:,} processes={counts['processes']:,}"
        )
        self.stdout.write(f"interaction sparsity={sparsity}")
        self.stdout.write(
            "Accepted offers are counted only from job_offer_accepted_date: "
            f"{summary['outcomes']['offer_accepted']}"
        )
