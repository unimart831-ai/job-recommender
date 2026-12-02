"""Verified JTH column contract.

Headers were read from the Zenodo record 21390581 files
(candidates.csv, jobs.csv, history.csv), cross-checked with the JTH v1.1
README. Do not add columns that were not observed.
"""

DATASET_ID = "JTH"
DATASET_VERSION = "1.1"
ZENODO_RECORD = "21390581"
ZENODO_DOI = "10.5281/zenodo.21390581"
LICENSE = "CC BY-NC 4.0"
CITATION = (
    "Romero, Julien; Millet, Yann; Behar, Eric. "
    "JTH: A Dataset for Evaluating Cold-Start and Temporal Dynamics in Job Recommendation. "
    "Proceedings of the 20th ACM Conference on Recommender Systems (RecSys '26). "
    "https://doi.org/10.1145/3773078.3831846"
)

RAW_FILES = ("candidates.csv", "jobs.csv", "history.csv")

REQUIRED_COLUMNS = {
    "candidates": ["candidate_id"],
    "jobs": ["job_id"],
    "history": ["application_id", "candidate_id", "job_id", "last_stage_reached"],
}

# Observed on the downloaded files. Extra columns are kept and reported.
OBSERVED_COLUMNS = {
    "candidates": [
        "candidate_id", "create_date", "skills", "expertise_area", "job_category",
        "years_experience", "actual_salary", "actual_daily_salary", "contract_type",
        "zipcode", "source", "llm_sex", "llm_nationality", "llm_languages_spoken",
        "llm_highest_diploma", "llm_from_top_university", "llm_multiple_degrees",
        "llm_ongoing_education", "llm_years_of_work_experience",
        "llm_number_of_previous_positions", "llm_number_of_unique_employers",
        "llm_management_experience", "llm_years_of_management_roles",
        "llm_industry_domains", "llm_entrepreneurial_experience",
        "llm_startup_experience", "llm_large_company_experience",
        "llm_freelance_experience", "llm_contract_experience",
        "llm_international_work_experience", "llm_remote_work_experience",
        "llm_average_job_duration_months", "llm_number_of_career_gaps",
        "llm_leadership_experience", "llm_hard_skills", "llm_soft_skills",
        "llm_programming_languages", "llm_tools_technologies", "llm_certifications",
        "llm_volunteer_experience", "llm_has_publications", "llm_has_patents",
        "llm_has_portfolio_or_github_or_website", "llm_has_linkedin",
        "llm_participated_in_competitions", "llm_hobbies", "llm_expertise_area",
        "llm_job_category", "llm_estimated_salary_eur_per_year",
        "llm_client_facing_role", "llm_values", "llm_seniority_level",
        "llm_age_bucket", "llm_graduation_recency",
    ],
    "jobs": [
        "job_id", "create_date", "job_category", "skills", "contract_type",
        "expertise_area", "years_experience", "zipcode", "salary", "daily_rate",
        "source", "llm_remote_possible", "llm_industry_domains", "llm_company_values",
        "llm_seniority_level", "llm_salary_estimation_eur_per_year",
        "llm_required_languages_spoken", "llm_required_lowest_diploma",
        "llm_required_years_of_work_experience", "llm_required_management_experience",
        "llm_is_startup", "llm_is_large_company", "llm_required_freelance_experience",
        "llm_required_contract_experience", "llm_required_international_work_experience",
        "llm_required_leadership_experience", "llm_hard_skills", "llm_soft_skills",
        "llm_programming_languages", "llm_tools_technologies", "llm_certifications",
        "llm_expertise_area", "llm_job_category", "llm_client_facing_role",
    ],
    "history": [
        "application_id", "candidate_id", "job_id", "spontaneous_application_date",
        "shortlist_date", "qualification_date", "resume_sent_to_company_date",
        "1st_interview_date", "2nd_interview_date", "3rd_interview_date",
        "4th_interview_date", "job_offer_proposed_date", "job_offer_accepted_date",
        "end_of_process_date", "last_stage_reached", "application_source",
    ],
}

# Ordered recruitment funnel. A non-null date means the process reached that stage.
# end_of_process_date is the last recorded action, not a success label.
FUNNEL_STAGES = [
    ("spontaneous_application", "spontaneous_application_date"),
    ("shortlist", "shortlist_date"),
    ("qualification", "qualification_date"),
    ("resume_sent_to_company", "resume_sent_to_company_date"),
    ("interview_1", "1st_interview_date"),
    ("interview_2", "2nd_interview_date"),
    ("interview_3", "3rd_interview_date"),
    ("interview_4", "4th_interview_date"),
    ("offer_proposed", "job_offer_proposed_date"),
    ("offer_accepted", "job_offer_accepted_date"),
]

DATE_COLUMNS = {
    "candidates": ["create_date"],
    "jobs": ["create_date"],
    "history": [column for _, column in FUNNEL_STAGES] + ["end_of_process_date"],
}

NUMERIC_COLUMNS = {
    "candidates": [
        "actual_salary", "actual_daily_salary", "llm_estimated_salary_eur_per_year",
        "llm_number_of_previous_positions", "llm_number_of_unique_employers",
        "llm_number_of_career_gaps",
    ],
    "jobs": [
        "salary", "daily_rate", "llm_salary_estimation_eur_per_year",
        "llm_required_years_of_work_experience",
    ],
    "history": [],
}

BOOL_COLUMNS = {
    "candidates": [
        "llm_from_top_university", "llm_multiple_degrees", "llm_ongoing_education",
        "llm_management_experience", "llm_entrepreneurial_experience",
        "llm_startup_experience", "llm_large_company_experience",
        "llm_freelance_experience", "llm_contract_experience",
        "llm_international_work_experience", "llm_remote_work_experience",
        "llm_leadership_experience", "llm_volunteer_experience",
        "llm_has_publications", "llm_has_patents",
        "llm_has_portfolio_or_github_or_website", "llm_has_linkedin",
        "llm_participated_in_competitions", "llm_client_facing_role",
    ],
    "jobs": [
        "llm_remote_possible", "llm_required_management_experience",
        "llm_is_startup", "llm_is_large_company", "llm_required_freelance_experience",
        "llm_required_contract_experience", "llm_required_international_work_experience",
        "llm_required_leadership_experience", "llm_client_facing_role",
    ],
    "history": [],
}

# Quasi-identifiers and attributes that must not appear in the public product
# or in the default text used for content-based matching.
SENSITIVE_COLUMNS = {
    "candidates": [
        "llm_sex", "llm_nationality", "llm_age_bucket", "actual_salary",
        "actual_daily_salary", "llm_estimated_salary_eur_per_year", "zipcode",
        "source", "llm_hobbies", "llm_values",
    ],
    "jobs": [
        "salary", "daily_rate", "llm_salary_estimation_eur_per_year", "zipcode",
        "source", "llm_company_values",
    ],
    "history": ["application_source"],
}

# Text and categorical attributes that are legitimate content features.
# Identifiers, dates, salaries, and demographic fields are excluded.
CONTENT_COLUMNS = {
    "candidates": [
        "skills", "expertise_area", "job_category", "years_experience", "contract_type",
        "llm_languages_spoken", "llm_highest_diploma", "llm_years_of_work_experience",
        "llm_industry_domains", "llm_hard_skills", "llm_soft_skills",
        "llm_programming_languages", "llm_tools_technologies", "llm_certifications",
        "llm_expertise_area", "llm_job_category", "llm_seniority_level",
        "llm_graduation_recency",
    ],
    "jobs": [
        "job_category", "skills", "contract_type", "expertise_area", "years_experience",
        "llm_industry_domains", "llm_seniority_level", "llm_required_languages_spoken",
        "llm_required_lowest_diploma", "llm_hard_skills", "llm_soft_skills",
        "llm_programming_languages", "llm_tools_technologies", "llm_certifications",
        "llm_expertise_area", "llm_job_category",
    ],
}

RARE_SKILL_SENTINEL = "_rare_skill_"
ID_COLUMNS = {
    "candidates": ["candidate_id"],
    "jobs": ["job_id"],
    "history": ["application_id", "candidate_id", "job_id"],
}


class DatasetSchemaError(ValueError):
    """Raised when a required JTH file or column is missing."""


def content_columns(table):
    columns = CONTENT_COLUMNS[table]
    forbidden = set(SENSITIVE_COLUMNS[table]) | set(ID_COLUMNS.get(table, []))
    overlap = sorted(set(columns) & forbidden)
    if overlap:
        raise DatasetSchemaError(f"Content columns overlap sensitive fields: {overlap}")
    return list(columns)
