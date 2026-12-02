from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.research.pipeline import prepare_dataset
from core.research.schema import DatasetSchemaError


class Command(BaseCommand):
    help = "Validate and clean the JTH CSV files into data/processed. Raw files are not modified."

    def add_arguments(self, parser):
        parser.add_argument("--data-dir", default=str(Path(settings.BASE_DIR) / "data"))
        parser.add_argument("--output-dir", default=str(Path(settings.PROCESSED_DIR)))

    def handle(self, *args, **options):
        try:
            result = prepare_dataset(options["data_dir"], options["output_dir"])
        except (DatasetSchemaError, FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(f"Cleaned tables written to {result['output_dir']}"))
        for table, rows in result["rows_clean"].items():
            raw = result["rows_raw"][table]
            self.stdout.write(f"{table}: {raw:,} raw rows, {rows:,} retained")
        self.stdout.write(f"Cleaning log: {result['cleaning_log']}")
