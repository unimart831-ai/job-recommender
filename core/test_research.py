import csv
from pathlib import Path

import json
import tempfile

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from core.research.eda import build_summary, run_eda
from core.research.pipeline import clean_tables, load_raw, prepare_dataset
from core.research.schema import DatasetSchemaError, content_columns


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _toy_dataset(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    _write_csv(root / "candidates.csv", [
        {"candidate_id": "c1", "create_date": "2020-01-01", "skills": "Python; SQL", "expertise_area": "Data",
         "job_category": "Analytics", "years_experience": "3-6 years", "actual_salary": "", "actual_daily_salary": "",
         "contract_type": "Permanent", "zipcode": "75", "source": "s", "llm_sex": "Female", "llm_from_top_university": "true"},
        {"candidate_id": "c1", "create_date": "2020-01-02", "skills": "Duplicate", "expertise_area": "",
         "job_category": "", "years_experience": "", "actual_salary": "nope", "actual_daily_salary": "",
         "contract_type": "", "zipcode": "", "source": "", "llm_sex": "", "llm_from_top_university": "false"},
        {"candidate_id": "c2", "create_date": "not-a-date", "skills": "_rare_skill_; Writing", "expertise_area": "",
         "job_category": "", "years_experience": "", "actual_salary": "40000", "actual_daily_salary": "nope",
         "contract_type": "", "zipcode": "", "source": "", "llm_sex": "", "llm_from_top_university": "maybe"},
        {"candidate_id": "", "create_date": "2021-01-01", "skills": "Dropped", "expertise_area": "",
         "job_category": "", "years_experience": "", "actual_salary": "", "actual_daily_salary": "",
         "contract_type": "", "zipcode": "", "source": "", "llm_sex": "", "llm_from_top_university": ""},
    ])
    _write_csv(root / "jobs.csv", [
        {"job_id": "j1", "create_date": "2020-02-01", "job_category": "Analytics", "skills": "Python",
         "contract_type": "Permanent", "expertise_area": "Data", "years_experience": "3-6", "zipcode": "75",
         "salary": "50000", "daily_rate": "", "source": "board"},
        {"job_id": "j2", "create_date": "2020-03-01", "job_category": "Design", "skills": "Writing",
         "contract_type": "Freelance", "expertise_area": "", "years_experience": "", "zipcode": "",
         "salary": "", "daily_rate": "", "source": ""},
    ])
    history_fields = {
        "spontaneous_application_date": "", "shortlist_date": "", "qualification_date": "",
        "resume_sent_to_company_date": "", "1st_interview_date": "", "2nd_interview_date": "",
        "3rd_interview_date": "", "4th_interview_date": "", "job_offer_proposed_date": "",
        "job_offer_accepted_date": "", "end_of_process_date": "", "last_stage_reached": "",
        "application_source": "agency",
    }
    first = dict(history_fields)
    first.update({
        "application_id": "a1", "candidate_id": "c1", "job_id": "j1",
        "spontaneous_application_date": "2020-04-01", "shortlist_date": "2020-04-10",
        "end_of_process_date": "2020-05-01", "last_stage_reached": "shortlist",
    })
    second = dict(history_fields)
    second.update({
        "application_id": "a2", "candidate_id": "c2", "job_id": "j2",
        "spontaneous_application_date": "2021-01-01", "job_offer_proposed_date": "2021-02-01",
        "job_offer_accepted_date": "2021-02-15", "end_of_process_date": "2021-02-15",
        "last_stage_reached": "job_offer_accepted",
    })
    orphan = dict(history_fields)
    orphan.update({
        "application_id": "a3", "candidate_id": "missing", "job_id": "j1",
        "end_of_process_date": "2021-03-01", "last_stage_reached": "end_of_process",
    })
    _write_csv(root / "history.csv", [first, second, orphan])


class ResearchPipelineTests(TestCase):
    def test_content_columns_exclude_sensitive_fields(self):
        for table in ("candidates", "jobs"):
            self.assertTrue(content_columns(table))
            self.assertNotIn("llm_sex", content_columns(table))
            self.assertNotIn("zipcode", content_columns(table))

    def test_missing_required_column_raises(self):
        frames = {
            "candidates": __import__("pandas").DataFrame({"name": ["a"]}),
            "jobs": __import__("pandas").DataFrame({"job_id": ["j"]}),
            "history": __import__("pandas").DataFrame({"application_id": ["a"], "candidate_id": ["c"], "job_id": ["j"], "last_stage_reached": ["x"]}),
        }
        with self.assertRaises(DatasetSchemaError):
            clean_tables(frames)

    def test_cleaning_keeps_processes_and_does_not_label_them_as_hires(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "raw"
            _toy_dataset(data)
            cleaned, decisions = clean_tables(load_raw(data))
            self.assertEqual(len(cleaned["candidates"]), 2)
            self.assertEqual(list(cleaned["candidates"]["candidate_id"]), ["c1", "c2"])
            self.assertEqual(len(cleaned["history"]), 3)
            accepted = int(cleaned["history"]["job_offer_accepted_date"].notna().sum())
            self.assertEqual(accepted, 1)
            self.assertLess(accepted, len(cleaned["history"]))
            kinds = {item["decision"] for item in decisions}
            self.assertIn("do_not_treat_process_as_positive_label", kinds)
            self.assertIn("drop_duplicate_identifiers", kinds)
            self.assertIn("coerce_invalid_numbers", kinds)
            summary = build_summary(cleaned)
            self.assertEqual(summary["outcomes"]["offer_accepted"], 1)
            self.assertEqual(summary["counts"]["orphan_candidate_rows"], 1)
            self.assertGreater(summary["sparsity"]["sparsity"], 0)
            out = Path(tmp) / "processed"
            result = prepare_dataset(data, out)
            self.assertTrue((out / "cleaning_log.json").is_file())
            self.assertEqual(result["rows_clean"]["jobs"], 2)
            eda = run_eda(out)
            self.assertEqual(eda["counts"]["processes"], 3)
            self.assertTrue((out / "figures" / "funnel_stages.html").is_file())

    def test_empty_history_does_not_crash(self):
        import pandas as pd
        frames = {
            "candidates": pd.DataFrame({"candidate_id": pd.Series(dtype="string")}),
            "jobs": pd.DataFrame({"job_id": pd.Series(dtype="string")}),
            "history": pd.DataFrame({
                "application_id": pd.Series(dtype="string"),
                "candidate_id": pd.Series(dtype="string"),
                "job_id": pd.Series(dtype="string"),
                "last_stage_reached": pd.Series(dtype="string"),
            }),
        }
        cleaned, _ = clean_tables(frames)
        summary = build_summary(cleaned)
        self.assertEqual(summary["counts"]["processes"], 0)
        self.assertIsNone(summary["sparsity"]["sparsity"])
        self.assertEqual(summary["outcomes"]["offer_accepted"], 0)

    def test_findings_page_is_public_and_lookup_is_staff_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            with override_settings(PROCESSED_DIR=Path(tmp)):
                public = self.client.get(reverse("research_lab"))
                self.assertEqual(public.status_code, 200)
                self.assertContains(public, "Recommender report")
                self.assertContains(public, "21390581")
                self.assertNotContains(public, "Candidate lookup")
                self.assertNotContains(public, "Female")

                user = User.objects.create_user("member", "member@example.com", "StrongPass!2026")
                self.client.force_login(user)
                member_view = self.client.get(reverse("research_lab"))
                self.assertEqual(member_view.status_code, 200)
                self.assertNotContains(member_view, "Candidate lookup")

                user.is_staff = True
                user.save()
                summary = {
                    "counts": {"candidates": 3, "jobs": 2, "processes": 4, "unique_candidates_in_history": 2,
                               "unique_jobs_in_history": 2, "unique_pairs": 3, "repeated_pairs": 1,
                               "orphan_candidate_rows": 0, "orphan_job_rows": 0, "candidates_with_no_history": 1,
                               "jobs_with_no_history": 0},
                    "sparsity": {"sparsity": 0.25},
                    "definition": {"interaction": "One history row is one process.", "relevance": "Only an accepted offer counts."},
                    "interactions_per_candidate": {"p50": 1, "max": 2},
                    "interactions_per_job": {"p50": 1, "max": 2},
                    "outcomes": {"offer_proposed": 1, "offer_accepted": 1, "offer_accepted_share_of_processes": 0.25},
                    "temporal": {"start": "2020-01-01", "end": "2020-02-01"},
                    "stages": {"shortlist": 2},
                    "missing": {"candidates": {}, "jobs": {}, "history": {}},
                    "figures": [],
                    "fingerprint": {"dataset": "JTH", "dataset_version": "1.1", "zenodo_record": "21390581", "license": "CC BY-NC 4.0"},
                }
                (Path(tmp) / "eda_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                filled = self.client.get(reverse("research_lab"))
                self.assertContains(filled, "chart-funnel")
                self.assertContains(filled, "21390581")
                self.assertContains(filled, "Recommender report")
                self.assertNotContains(filled, "Table structure")
                self.assertNotContains(filled, "Female")
                blocked = self.client.get("/research/figures/secret.txt/")
                self.assertEqual(blocked.status_code, 404)
