"""Map a JTH vacancy onto a public Job row.

The source file has no title, company, or description. The public title
comes from job_category, then llm_job_category, then the first listed skill.
Salary, postcode, source, and company values stay out of the catalogue.
"""
from __future__ import annotations

RARE = {"_rare_job_category_", "_rare_skill_", "_rare_nationality_"}


def cell(row, column) -> str:
    value = row.get(column, "")
    if value is None:
        return ""
    try:
        import pandas as pd
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return text


def parts(value: str) -> list[str]:
    kept = []
    for piece in value.split(";"):
        token = piece.strip()
        if token and token.lower() not in RARE:
            kept.append(token)
    return kept


ACRONYMS = {
    "qa": "QA",
    "sre": "SRE",
    "devops": "DevOps",
    "it": "IT",
    "bi": "BI",
    "ui": "UI",
    "ux": "UX",
    "moa": "MOA",
    "moe": "MOE",
    "erp": "ERP",
    "crm": "CRM",
    "cto": "CTO",
    "cio": "CIO",
    "ciso": "CISO",
    "sap": "SAP",
    "aws": "AWS",
    "ai": "AI",
    "ml": "ML",
}


def _format_title(label: str) -> str:
    words = label.replace("_", " ").split()
    out = []
    for idx, word in enumerate(words):
        key = word.lower()
        if key in ACRONYMS:
            out.append(ACRONYMS[key])
        elif idx == 0:
            out.append(word[:1].upper() + word[1:])
        else:
            out.append(word)
    return " ".join(out)[:255]


def job_title(row) -> str:
    for column in ("job_category", "llm_job_category", "skills"):
        labels = parts(cell(row, column))
        if labels:
            return _format_title(labels[0])
    return "Vacancy"


def job_defaults(row) -> dict:
    skill_bits = []
    seen = set()
    for column in ("skills", "llm_hard_skills", "llm_programming_languages", "llm_tools_technologies"):
        for token in parts(cell(row, column)):
            key = token.lower()
            if key in seen:
                continue
            seen.add(key)
            skill_bits.append(token)
    description = []
    for column, label in (
        ("skills", "Skills"),
        ("expertise_area", "Expertise"),
        ("contract_type", "Contract"),
        ("years_experience", "Experience"),
        ("llm_seniority_level", "Seniority"),
    ):
        tokens = parts(cell(row, column))
        if tokens:
            description.append(f"{label}: {', '.join(tokens)}")
    return {
        "title": job_title(row),
        "company": "",
        "location": "",
        "description": "\n".join(description),
        "skills": ", ".join(skill_bits),
        "employment_type": cell(row, "contract_type")[:100],
        "source_url": "",
        "is_active": True,
    }
