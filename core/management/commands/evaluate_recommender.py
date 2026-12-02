from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.recommend.experiment import load_tables, split_processes
from core.recommend.service import clear_model_cache, get_model
from core.recommend.store import read_report


class Command(BaseCommand):
    help = "Recompute held-out metrics for the saved model, or print the report from the last training run."

    def add_arguments(self, parser):
        parser.add_argument("--print", action="store_true", help="Print the saved report without scoring again.")

    def handle(self, *args, **options):
        root = Path(settings.ARTIFACTS_DIR)
        if options["print"]:
            report = read_report(root)
            if not report or "evaluation" not in report:
                raise CommandError("No saved evaluation. Run python manage.py train_recommender first.")
            self._print(report["evaluation"])
            return
        clear_model_cache()
        model = get_model()
        if model is None:
            raise CommandError("No saved model. Run python manage.py train_recommender first.")
        processed = Path(settings.PROCESSED_DIR)
        try:
            _candidates, jobs, interactions = load_tables(processed)
            _train, _validation, test, _earlier, cutoff, _validation_cutoff = split_processes(interactions)
        except (FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc)) from exc
        from core.recommend.experiment import _evaluate, _hidden_jobs
        hidden = _hidden_jobs(model, jobs, cutoff)
        report = read_report(root)
        saved = (report or {}).get("metadata", {}).get("weights") or {"content": 0.5, "collaborative": 0.0, "popularity": 0.5}
        comparison = {}
        for name, weights in (
            ("popularity", {"content": 0, "collaborative": 0, "popularity": 1}),
            ("content", {"content": 1, "collaborative": 0, "popularity": 0}),
            ("collaborative", {"content": 0, "collaborative": 1, "popularity": 0}),
            ("hybrid", saved),
        ):
            model.weights = dict(weights)
            users = list(model.cf_index) if name == "collaborative" else None
            metrics, _ranked = _evaluate(model, test, hidden, users=users)
            comparison[name] = metrics
        model.weights = dict(saved)
        self._print({"comparison": comparison, "cutoff": str(cutoff)})

    def _print(self, report):
        self.stdout.write(f"Cutoff: {report.get('cutoff')}")
        for name, metrics in report.get("comparison", {}).items():
            self.stdout.write(
                f"{name}: users {metrics.get('users', 0)}, "
                f"P@10 {metrics.get('precision@10')}, R@10 {metrics.get('recall@10')}, NDCG@10 {metrics.get('ndcg@10')}"
            )
