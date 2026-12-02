from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.recommend.experiment import run_experiment
from core.recommend.store import save_run


class Command(BaseCommand):
    help = "Train popularity, content, and collaborative models, choose hybrid weights on a time-based validation split, and save the run."

    def handle(self, *args, **options):
        processed = Path(settings.PROCESSED_DIR)
        if not (processed / "history.csv").is_file():
            raise CommandError("Cleaned tables are missing. Run python manage.py prepare_data first.")
        try:
            model, report = run_experiment(processed, log=self.stdout.write)
        except (FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc)) from exc
        folder = save_run(model, report, Path(settings.ARTIFACTS_DIR))
        weights = report["weights"]
        self.stdout.write(self.style.SUCCESS(f"Saved {folder.name}"))
        self.stdout.write(
            "Hybrid weights from validation NDCG@10: "
            f"content {weights['content']}, collaborative {weights['collaborative']}, popularity {weights['popularity']}"
        )
        for name, metrics in report["comparison"].items():
            self.stdout.write(
                f"{name}: users {metrics.get('users', 0)}, "
                f"P@10 {metrics.get('precision@10')}, R@10 {metrics.get('recall@10')}, NDCG@10 {metrics.get('ndcg@10')}"
            )
