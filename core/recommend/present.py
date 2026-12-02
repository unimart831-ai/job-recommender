"""Format the saved evaluation report for the model sections of /research/."""
from __future__ import annotations

import re


def _num(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _count(value):
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _day(value):
    text = str(value or "")
    return text[:10] if len(text) >= 10 else (text or "—")


def _weight(value):
    if value is None:
        return "—"
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:g}"


NAMES = {
    "content": "Content (TF-IDF)",
    "hybrid": "Hybrid",
    "collaborative": "Collaborative (SVD)",
    "popularity": "Popularity",
}


def _row(key, metrics, best, best_ndcg=0):
    m = metrics or {}
    ndcg_val = m.get("ndcg@10") or 0
    bar_pct = round((ndcg_val / best_ndcg) * 100, 1) if best_ndcg > 0 else 0
    return {
        "name": NAMES.get(key, key.capitalize()),
        "best": best,
        "bar_pct": max(bar_pct, 2.0) if ndcg_val > 0 else 0,
        "users": _count(m.get("users")),
        "p5": _num(m.get("precision@5")),
        "r5": _num(m.get("recall@5")),
        "n5": _num(m.get("ndcg@5")),
        "p10": _num(m.get("precision@10")),
        "r10": _num(m.get("recall@10")),
        "n10": _num(m.get("ndcg@10")),
        "map10": _num(m.get("map@10")),
        "mrr": _num(m.get("mrr")),
        "hr10": _num(m.get("hit_rate@10")),
    }


def present_report(bundle: dict | None) -> dict:
    if not bundle or "evaluation" not in bundle:
        return {"trained": False}

    ev = bundle["evaluation"]
    meta = bundle.get("metadata") or {}
    config = meta.get("config") or {}
    weights = ev.get("weights") or meta.get("weights") or {}
    comp = ev.get("comparison") or {}
    counts = ev.get("counts") or {}
    cold = ev.get("cold_start") or {}
    beyond = ev.get("beyond_accuracy") or {}
    content, hybrid = comp.get("content") or {}, comp.get("hybrid") or {}
    collab, pop = comp.get("collaborative") or {}, comp.get("popularity") or {}

    order = [k for k in ("content", "hybrid", "collaborative", "popularity") if k in comp]
    order += [k for k in comp if k not in order]
    best = max((comp[k].get("ndcg@10") or 0 for k in order), default=0)
    rows = [_row(k, comp[k], comp[k].get("ndcg@10") == best and best > 0, best) for k in order]

    w_c, w_f, w_p = (_weight(weights.get(k)) for k in ("content", "collaborative", "popularity"))
    cutoff = _day(ev.get("cutoff") or meta.get("cutoff"))
    val_cutoff = _day(ev.get("validation_cutoff") or meta.get("validation_cutoff"))
    n_catalogue = meta.get("jobs") or 6011

    cf_note = ev.get("cf_note") or meta.get("cf_note") or ""
    match = re.search(r"([\d,]+) candidates and ([\d,]+) jobs", cf_note)
    cf_users, cf_jobs = (match.group(1), match.group(2)) if match else ("—", "—")

    factors = [
        ("Profile & vacancy text",
         "Skills, programming languages, tools, certifications, job category, expertise area, seniority, spoken languages, diploma and contract type. Live accounts use headline, skills, education, experience and bio."),
        ("Recruitment history",
         "For dataset candidates with ≥ 2 prior processes, co-application patterns capture which vacancies attract similar profiles. Stage depth (1 application → 5 accepted offer) weights stronger outcomes higher."),
        ("Filtering & exclusions",
         "Vacancies already viewed, saved or applied to are removed before ranking. Protected and sensitive attributes (sex, age, nationality, salary, postcode) are excluded from every model."),
    ]

    models = [
        ("Popularity",
         f"Sums training stage weights per job with exponential decay exp(−Δdays / {config.get('popularity_half_life_days', 365)}).",
         "Surfaces recently active vacancies with high recruiter volume; identical list for every candidate.",
         "Non-personalised baseline; ignores candidate fit."),
        ("Content (TF-IDF)",
         f"Vectorises allow-listed text into {config.get('max_features', 8000):,} unigrams/bigrams (min_df = {config.get('min_df', 2)}) and ranks by cosine similarity.",
         "Matches vacancies whose required skills, tools and domain wording overlap the candidate profile.",
         "Scores 100% of users including cold start, but relies on lexical overlap."),
        ("Collaborative (SVD)",
         f"Factorises the stage-weighted interaction matrix into k = {config.get('svd_components', 32)} latent factors (users with ≥ {config.get('cf_min_processes', 2)} processes).",
         "Infers latent affinities from candidates who progressed on similar vacancies in the past.",
         f"Covers {cf_users} warm users × {cf_jobs} jobs; cannot score cold-start users."),
        ("Hybrid",
         "Min–max scales each model per user to [0, 1] and blends using validation-selected weights.",
         "Combines text fit with collaborative history where available, falling back to content for cold-start users.",
         "Depends on collaborative signal quality on warm users."),
    ]

    split = [
        ("Train", f"< {val_cutoff}", _count(counts.get("train_processes")), "Fit models for weight selection"),
        ("Validation", f"{val_cutoff[:7]} to {cutoff[:7]}", _count(counts.get("validation_processes")), "Select hybrid weights (NDCG@10)"),
        ("Refit", f"< {cutoff}", _count(counts.get("earlier_processes")), "Refit all models with frozen weights"),
        ("Test", f"≥ {cutoff}", _count(counts.get("test_processes")),
         f"Single evaluation pass, {_count(hybrid.get('users'))} users"),
    ]

    c10, p10 = content.get("ndcg@10"), pop.get("ndcg@10")
    lift = f"{c10 / p10:.0f}×" if c10 and p10 else "—"
    hr_c = content.get("hit_rate@10") or 0
    hr_p = pop.get("hit_rate@10") or 0
    hr_lift = f"{hr_c / hr_p:.0f}×" if hr_c and hr_p else "—"
    random_hr = 10 / n_catalogue
    val_best = max((g.get("ndcg@10") or 0 for g in ev.get("validation_grid") or []), default=None)
    val_content = next(
        (g.get("ndcg@10") for g in ev.get("validation_grid") or []
         if g.get("content") == 1 and g.get("collaborative") == 0),
        None,
    )
    cold_share = (cold.get("users") or 0) / hybrid["users"] if hybrid.get("users") else None
    gap = (c10 or 0) - (hybrid.get("ndcg@10") or 0)

    findings = [
        ("Scale of the numbers",
         f"Most test users engage with 1 new vacancy out of {n_catalogue:,}, so random top-10 ranking hits about "
         f"{random_hr:.2%} of users. Popularity ({hr_p:.2%}) is close to random; Content ({hr_c:.2%}) is "
         f"{hr_lift} higher in Hit rate@10 and {lift} higher in NDCG@10 ({_num(c10)} vs {_num(p10)})."),
        ("Why NDCG@10 is primary",
         "NDCG@10 rewards placing a relevant vacancy at rank 1 instead of rank 10, and weights deeper funnel stages "
         "(interviews and accepted offers) higher than early applications. Precision@10 is naturally capped near 0.10 "
         "when a user has only one relevant item."),
        ("Content vs. Hybrid",
         f"Hybrid led on validation ({_num(val_best)} vs {_num(val_content)}) but trails Content by {gap:.4f} on test. "
         f"{_count(cold.get('users'))} of {_count(hybrid.get('users'))} test users "
         + (f"({cold_share:.1%}) " if cold_share else "")
         + "have no CF vector (so Hybrid = Content for them); sparse SVD added noise on the "
         f"{_count(collab.get('users'))} warm users. Locked weights were not re-tuned on test."),
        ("Collaborative scope & Recall / MRR",
         f"Recall@10 ({content.get('recall@10', 0):.2%} for Content) is the share of a user's future vacancies caught in the top 10, "
         f"and MRR ({_num(content.get('mrr'))}) tracks how high the first hit ranks. The Collaborative row (n = {_count(collab.get('users'))}) "
         "covers only warm users with SVD factors and a new post-cutoff vacancy."),
    ]

    metric_defs = [
        ("Precision@10", "Share of the 10 recommended jobs that were relevant."),
        ("Recall@10", "Share of the candidate's future jobs caught in the top 10."),
        ("NDCG@10", "Ranking quality: rewards placing relevant jobs higher and weights deeper funnel stages (1–5)."),
        ("MRR", "Mean reciprocal rank: how high up the list the first relevant job appears (1.0 = rank #1)."),
        ("Hit rate@10", "Share of candidates with at least one relevant job in the top 10."),
    ]

    cov = beyond.get("catalog_coverage")
    beyond_rows = [
        ("Cold-start NDCG@10", _num(cold.get("ndcg@10")),
         f"Users without CF factors (n = {_count(cold.get('users'))}); hit rate@10 {_num(cold.get('hit_rate@10'))}."),
        ("Catalogue coverage", _num(cov),
         f"Distinct vacancies in any hybrid top-10 list / {n_catalogue:,}"
         + (f" ({round(cov * n_catalogue):,} vacancies)." if isinstance(cov, float) else ".")),
        ("Intra-list diversity", _num(beyond.get("intra_list_diversity")),
         "Mean pairwise (1 − TF-IDF cosine) within each top-10 list."),
        ("Novelty", _num(beyond.get("novelty"), 2),
         "Mean self-information −log₂ p(item) of recommended vacancies, in bits."),
        ("Popularity percentile", _num(beyond.get("popularity_percentile")),
         "Mean training-popularity percentile of recommended items; 0.5 = catalogue median."),
    ]

    grid = []
    for g in ev.get("validation_grid") or []:
        chosen = (_weight(g.get("content")), _weight(g.get("collaborative")), _weight(g.get("popularity"))) == (w_c, w_f, w_p)
        grid.append({
            "c": _weight(g.get("content")), "f": _weight(g.get("collaborative")), "p": _weight(g.get("popularity")),
            "ndcg": _num(g.get("ndcg@10")), "users": _count(g.get("users")), "chosen": chosen,
        })

    return {
        "trained": True,
        "version": meta.get("version") or "",
        "cutoff": cutoff,
        "formula": f"score(u, j) = {w_c}·content + {w_f}·collaborative + {w_p}·popularity",
        "factors": factors,
        "models": models,
        "split": split,
        "rows": rows,
        "findings": findings,
        "metric_defs": metric_defs,
        "beyond_rows": beyond_rows,
        "grid": grid,
        "relevance": ev.get("relevance") or "",
    }
