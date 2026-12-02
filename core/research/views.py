import json
import re
from pathlib import Path

from django.conf import settings
from django.contrib.admin.views.decorators import staff_member_required
from django.http import FileResponse, Http404
from django.shortcuts import render

from core.recommend.present import present_report
from core.recommend.service import artifact_root, recommend_candidate
from core.recommend.store import read_report

from .dashboard import build_dashboard

FIGURE_NAME = re.compile(r"[a-z0-9_]+\.html")
CANDIDATE_QUERY = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
PUBLISHED_DIR = Path(__file__).resolve().parent / "published"


def _processed_dir() -> Path:
    return Path(settings.PROCESSED_DIR)


def _read_published_report() -> dict | None:
    eval_path = PUBLISHED_DIR / "evaluation.json"
    meta_path = PUBLISHED_DIR / "metadata.json"
    if not eval_path.is_file():
        return None
    bundle = {"evaluation": json.loads(eval_path.read_text(encoding="utf-8"))}
    if meta_path.is_file():
        bundle["metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))
    return bundle


def research_lab(request):
    summary_path = _processed_dir() / "eda_summary.json"
    if not summary_path.is_file():
        summary_path = PUBLISHED_DIR / "eda_summary.json"
    if not summary_path.is_file():
        return render(request, "core/research.html", {"ready": False})
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    context = build_dashboard(summary, _processed_dir())
    report_bundle = read_report(artifact_root()) or _read_published_report()
    context["model_panel"] = present_report(report_bundle)
    context["inspection"] = _inspection(request, context["model_panel"]["trained"])
    return render(request, "core/research.html", context)


def _inspection(request, trained: bool) -> dict:
    query = request.GET.get("candidate", "").strip()
    result = {"query": query, "rows": [], "error": ""}
    if not request.user.is_staff or not query or not trained:
        return result
    if not CANDIDATE_QUERY.fullmatch(query):
        result["error"] = "Use the candidate id from the dataset. Letters, numbers, underscores, and hyphens only."
        return result
    result["rows"] = [
        {"job_id": item["job_id"], "score": f"{item['score']:.3f}", "reason": item.get("reason") or ""}
        for item in recommend_candidate(query, k=8)
    ]
    return result


@staff_member_required(login_url="login")
def research_figure(request, name):
    if not FIGURE_NAME.fullmatch(name):
        raise Http404("Unknown figure.")
    path = _processed_dir() / "figures" / name
    if not path.is_file():
        raise Http404("Figure has not been generated.")
    return FileResponse(path.open("rb"), content_type="text/html")
