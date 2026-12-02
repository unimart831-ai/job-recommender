# CareerMatch — Job Opportunity Recommendation Platform

- **Live Prototype:** https://job-recommender-production-a987f7b4.up.railway.app/
- **Findings & Evaluation Report:** https://job-recommender-production-a987f7b4.up.railway.app/findings/

A Django 5 job-discovery web application and offline recommender-systems research benchmark built on the **JTH v1.1** recruitment history dataset.

## Overview

CareerMatch separates its **offline research pipeline** from its **live web product**:

- **Candidate web app:** Email-based authentication, candidate profile management, a searchable 3-column job directory (`6,011` vacancies), opportunity detail pages, saved jobs, interaction logging, and personalized dashboard recommendations with matched-term explanations.
- **Recommender engine (`core/recommend/`):** Compares four rankers on a strict chronological split — time-decayed **Popularity**, **Content-Based TF-IDF**, **Collaborative Filtering (`TruncatedSVD`)**, and a validation-tuned **Hybrid** blend — persisted as versioned `joblib` artifacts.
- **Findings Report (`/findings/`):** Publicly accessible (no login required) analytical report with interactive EDA charts, data-preparation summary, model comparison, held-out evaluation results, and beyond-accuracy metrics (plus staff-only JTH `candidate_id` lookup).

## Tech Stack

- **Backend:** Django 5, Gunicorn, WhiteNoise, PostgreSQL (`dj-database-url` / `psycopg`) or SQLite locally
- **Frontend:** Django Templates, HTML, CSS, vanilla JavaScript, Plotly.js
- **Data & ML:** pandas, NumPy, SciPy, scikit-learn, joblib

## Project Structure

```text
CareerMatch/
├── config/                     # Django settings, URLs, WSGI/ASGI
├── core/
│   ├── models.py               # CandidateProfile, Job, JobInteraction, SavedJob
│   ├── views.py                # Product pages, search, dashboard, job detail
│   ├── catalogue.py            # JTH vacancy → public Job mapping (role titles & skills)
│   ├── management/commands/    # prepare_data, run_eda, import_jobs, train_recommender, evaluate_recommender
│   ├── recommend/              # CareerMatchModel, signals, temporal experiment, metrics, store, service
│   └── research/               # JTH schema contract, cleaning pipeline, EDA, staff /research/ views
├── static/ & templates/        # Stylesheets, hero imagery, and Django templates
├── download_data.py            # Downloads JTH v1.1 CSVs from Zenodo 21390581
├── manage.py                   # Django CLI entry point
├── railway.toml & Procfile     # Railway deployment configuration
└── requirements.txt            # Python dependencies
```

## Setup & Reproduction (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser
```

### 1. Download, clean, and explore the JTH dataset

```powershell
python download_data.py
python manage.py prepare_data
python manage.py run_eda
```

- `prepare_data` validates and cleans raw CSVs into `data/processed/` with SHA-256 checksums without modifying raw files.
- `run_eda` writes aggregate statistics to `data/processed/eda_summary.json`.

### 2. Import the job catalogue and train the recommender

```powershell
python manage.py import_jobs
python manage.py train_recommender
python manage.py evaluate_recommender --print
```

- `import_jobs` populates Django's `Job` table (`6,011` vacancies). Because `jobs.csv` has no raw title column, titles are derived from `job_category`, falling back to `llm_job_category`, then the first listed skill.
- `train_recommender` runs the chronological experiment and saves `model.joblib`, `metadata.json`, `evaluation.json`, and `latest.json` under `artifacts/recommender/`.

### 3. Run locally & test

```powershell
python manage.py runserver
python manage.py test core.tests core.test_research core.test_recommend
```

- Product app: http://127.0.0.1:8000/
- Job directory: http://127.0.0.1:8000/jobs/
- Findings report (public): http://127.0.0.1:8000/findings/
- Admin: http://127.0.0.1:8000/admin/


## Measured Evaluation Results (`20261123T141639Z`)

Evaluated chronologically on JTH v1.1 (Zenodo `21390581`): train `< 2023-04-02` (`26,423` processes), validation `2023-04-02`–`2024-04-14` (`6,617`), refit on all `33,040` pre-cutoff processes, and held-out test `≥ 2024-04-14` (`8,268` processes across `6,739` candidates). Hybrid weights (`0.25` content, `0.75` collaborative, `0.00` popularity) were locked on validation NDCG@10.

| Model | Users | Precision@10 | Recall@10 | NDCG@10 | MRR | Hit Rate@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Content (TF-IDF)** | 6,739 | 0.0060 | 0.0527 | **0.0273** | 0.0206 | **5.86%** |
| **Hybrid** | 6,739 | 0.0058 | 0.0518 | 0.0268 | 0.0202 | 5.70% |
| **Collaborative (SVD)\*** | 645\* | 0.0009 | 0.0070 | 0.0036 | 0.0029 | 0.78% |
| **Popularity** | 6,739 | 0.0002 | 0.0014 | 0.0005 | 0.0003 | 0.18% |

\*Collaborative-only evaluates candidates with ≥ 2 training processes who also started a new post-cutoff process (`n = 645`).

- **Cold-start subset** (`6,094` test users without SVD factors): NDCG@10 `0.0289`, Hit Rate@10 `6.09%`.
- **Beyond accuracy (Hybrid Top-10):** Catalogue coverage `76.1%`, intra-list diversity `0.646`, novelty `18.95` bits, popularity percentile `0.59`.
- **Live ranking boundary:** Signed-in CareerMatch accounts are never treated as JTH `candidate_id`s; the dashboard ranks profiles from their own text (`rank_text`) and surfaces matched TF-IDF terms.

## Dataset, Privacy & Licence

- **Dataset:** JTH v1.1 — https://zenodo.org/records/21390581 (DOI `10.5281/zenodo.21390581`), licensed **CC BY-NC 4.0** (non-commercial research and teaching only).
- **Citation:** Romero, J., Millet, Y., & Behar, E. *JTH: A Dataset for Evaluating Cold-Start and Temporal Dynamics in Job Recommendation.* ACM RecSys 2026. https://doi.org/10.1145/3773078.3831846
- **Privacy:** Protected and sensitive columns (`llm_sex`, `llm_age_bucket`, `llm_nationality`, salaries, `zipcode`, `source`, `llm_hobbies`, values) are excluded from TF-IDF features, the public catalogue, and explanations. Do not publish raw candidate-level data.


## Deploy on Railway

The repository includes `railway.toml`, `Procfile`, `.python-version`, `.env.example`, WhiteNoise static-file serving, Gunicorn, and `dj-database-url` PostgreSQL support.

1. Push the repository to GitHub (keep `data/` and `artifacts/` gitignored).
2. In Railway, click **New Project → Deploy from GitHub repo** and select this repository.
3. Click **+ New → Database → Add PostgreSQL** (Railway automatically injects `DATABASE_URL`).
4. Under **Service → Variables**, add:
   - `DJANGO_SECRET_KEY` — random secret key (`python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"`)
   - `DJANGO_DEBUG=False`
   - *(Optional)* Attach a Railway Volume mounted at `/data` and set `CAREERMATCH_PROCESSED_DIR=/data/processed` and `CAREERMATCH_ARTIFACTS_DIR=/data/artifacts/recommender`.
5. Railway automatically runs `collectstatic`, `migrate`, `bootstrap_jobs` (auto-populating all 6,011 vacancies on first deploy), and starts Gunicorn, verifying health at `/health/`.
6. Both `/jobs/` (all 6,011 vacancies), `/dashboard/` (live TF-IDF recommendations), and `/findings/` (published aggregate charts & test evaluation) work out of the box on deploy.

## Production Checklist

Before any production deployment:
- Replace the development `SECRET_KEY` with an environment variable, set `DEBUG=False`, and configure `ALLOWED_HOSTS`.
- Switch from SQLite to PostgreSQL with encrypted credentials and enable HTTPS / secure cookies.
- Add rate limiting, email verification, password reset, consent/data-retention controls, and a formal fairness audit.
- Replace the CC BY-NC 4.0 JTH dataset with commercially licensed vacancy data.
