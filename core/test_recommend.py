import tempfile
from pathlib import Path

import pandas as pd
from django.test import TestCase

from core.recommend.metrics import ndcg_at_k, precision_at_k, recall_at_k
from core.recommend.model import CareerMatchModel, reason_text
from core.recommend.signals import documents, interaction_table
from core.recommend.store import load_latest, save_run


def _frames():
    candidates = pd.DataFrame({
        "candidate_id": ["c1", "c2", "c3"],
        "skills": ["python sql", "excel", "python"],
        "job_category": ["data", "admin", "data"],
    })
    jobs = pd.DataFrame({
        "job_id": ["j_python", "j_excel", "j_popular", "j_other"],
        "create_date": ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01"],
        "skills": ["python sql", "excel sheets", "general", "writing"],
        "job_category": ["data", "admin", "ops", "design"],
    })
    history = pd.DataFrame({
        "candidate_id": ["c1", "c1", "c2", "c2", "c2", "c3", "c3"],
        "job_id": ["j_python", "j_other", "j_popular", "j_excel", "j_popular", "j_python", "j_python"],
        "end_of_process_date": ["2020-01-10", "2020-02-01", "2020-01-05", "2020-01-06", "2020-01-07", "2020-03-01", "2020-03-02"],
        "last_stage_reached": ["Shortlist", "Qualification", "Shortlist", "Shortlist", "1st Interview", "Offer Accepted", "Offer Accepted"],
        "job_offer_accepted_date": [None, None, None, None, None, "2020-03-01", "2020-03-02"],
    })
    return candidates, jobs, interaction_table(history)


class RecommendTests(TestCase):
    def test_stage_weight_marks_only_an_accepted_offer_as_the_top_gain(self):
        _candidates, _jobs, interactions = _frames()
        accepted = interactions[interactions["job_id"] == "j_python"]
        self.assertEqual(accepted["weight"].max(), 5)
        self.assertLess(interactions[interactions["job_id"] == "j_other"]["weight"].max(), 5)

    def test_content_text_skips_sensitive_fields(self):
        frame = pd.DataFrame({
            "candidate_id": ["c1"],
            "skills": ["python"],
            "llm_sex": ["Female"],
            "actual_salary": ["90000"],
        })
        text = documents(frame, "candidates").iloc[0]
        self.assertIn("python", text)
        self.assertNotIn("female", text)
        self.assertNotIn("90000", text)

    def test_content_ranks_the_overlapping_skill_first(self):
        candidates, jobs, interactions = _frames()
        model = CareerMatchModel({"min_df": 1, "svd_components": 2, "cf_min_processes": 1})
        model.weights = {"content": 1, "collaborative": 0, "popularity": 0}
        model.fit(candidates, jobs, interactions.iloc[0:0], pd.Timestamp("2021-01-01"))
        ranked = model.rank_text("python sql", k=4, explain=True)
        self.assertEqual(ranked[0]["job_id"], "j_python")
        self.assertTrue(ranked[0]["terms"])
        self.assertIn("python", ranked[0]["terms"])

    def test_unknown_candidate_and_empty_profile_return_nothing(self):
        candidates, jobs, interactions = _frames()
        model = CareerMatchModel({"min_df": 1, "svd_components": 2, "cf_min_processes": 1})
        model.fit(candidates, jobs, interactions, pd.Timestamp("2021-01-01"))
        self.assertEqual(model.rank_candidate("missing"), [])
        self.assertEqual(model.rank_text("   "), [])

    def test_seen_jobs_are_excluded(self):
        candidates, jobs, interactions = _frames()
        model = CareerMatchModel({"min_df": 1, "svd_components": 2, "cf_min_processes": 1})
        model.weights = {"content": 1, "collaborative": 0, "popularity": 0}
        model.fit(candidates, jobs, interactions[interactions["candidate_id"] == "c1"], pd.Timestamp("2021-01-01"))
        ranked = [item["job_id"] for item in model.rank_candidate("c1", k=4)]
        self.assertNotIn("j_python", ranked)
        self.assertNotIn("j_other", ranked)

    def test_reason_does_not_invent_a_skill(self):
        text = reason_text({"content": 0.2, "collaborative": 0.0, "popularity": 0.9}, [])
        self.assertNotIn("Shared terms", text)
        self.assertIn("Frequently present", text)

    def test_metrics_on_a_known_list(self):
        self.assertEqual(precision_at_k(["a", "b", "c"], {"a", "c"}, 2), 0.5)
        self.assertEqual(recall_at_k(["a", "b"], {"a", "c"}, 2), 0.5)
        self.assertAlmostEqual(ndcg_at_k(["a"], {"a": 1}, 1), 1)

    def test_model_round_trip(self):
        candidates, jobs, interactions = _frames()
        model = CareerMatchModel({"min_df": 1, "svd_components": 2, "cf_min_processes": 1})
        model.fit(candidates, jobs, interactions, pd.Timestamp("2021-01-01"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = save_run(model, {"weights": model.weights, "comparison": {}, "cutoff": "2021-01-01"}, tmp)
            loaded = load_latest(tmp)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded.job_ids), 4)
            self.assertTrue((Path(folder) / "evaluation.json").is_file())

    def test_missing_artifact_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(load_latest(tmp))

    def test_catalogue_title_skips_a_rare_category_and_salary(self):
        from core.catalogue import job_defaults
        rare = job_defaults({
            "job_category": "_rare_job_category_;data engineer",
            "skills": "_rare_skill_;python;sql",
            "llm_hard_skills": "python",
            "salary": "90000",
            "zipcode": "75001",
            "llm_company_values": "secret culture",
        })
        self.assertEqual(rare["title"], "Data engineer")
        self.assertNotIn("rare", rare["skills"].lower())
        self.assertEqual(rare["skills"].lower().count("python"), 1)
        self.assertNotIn("90000", rare["description"])
        self.assertNotIn("75001", rare["description"])
        self.assertNotIn("secret", rare["description"])
        self.assertEqual(rare["company"], "")
        blank = job_defaults({"job_category": "", "skills": ""})
        self.assertEqual(blank["title"], "Vacancy")

    def test_temporal_experiment_writes_four_systems(self):
        from core.recommend.experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pd.DataFrame({
                "candidate_id": ["c1", "c2", "c3"],
                "skills": ["python sql", "excel", "python"],
                "job_category": ["data", "admin", "data"],
            }).to_csv(folder / "candidates.csv", index=False)
            pd.DataFrame({
                "job_id": ["j1", "j2", "j3", "j4"],
                "create_date": ["2019-01-01"] * 4,
                "skills": ["python sql", "excel", "writing", "python"],
                "job_category": ["data", "admin", "design", "data"],
            }).to_csv(folder / "jobs.csv", index=False)
            rows = []
            days = ["2020-01-05", "2020-02-05", "2020-03-05", "2020-04-05", "2020-05-05", "2020-06-05",
                    "2020-07-05", "2020-08-05", "2020-09-05", "2020-10-05", "2020-11-05", "2020-12-05"]
            pairs = [("c1", "j1"), ("c1", "j2"), ("c2", "j2"), ("c2", "j3"), ("c3", "j1"), ("c3", "j4"),
                     ("c1", "j3"), ("c2", "j1"), ("c3", "j2"), ("c1", "j4"), ("c2", "j4"), ("c3", "j3")]
            for day, (candidate_id, job_id) in zip(days, pairs):
                rows.append({
                    "candidate_id": candidate_id,
                    "job_id": job_id,
                    "end_of_process_date": day,
                    "last_stage_reached": "Shortlist",
                })
            pd.DataFrame(rows).to_csv(folder / "history.csv", index=False)
            model, report = run_experiment(folder, {"min_df": 1, "svd_components": 2, "cf_min_processes": 1})
            self.assertEqual(set(report["comparison"]), {"popularity", "content", "collaborative", "hybrid"})
            self.assertIn("ndcg@10", report["comparison"]["hybrid"])
            self.assertEqual(len(model.job_ids), 4)
