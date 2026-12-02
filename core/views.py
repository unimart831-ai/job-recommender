from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required, user_passes_test
from django.db.models import Count, Q
from django.http import JsonResponse
from .models import Job, JobInteraction, SavedJob, CandidateProfile
from .forms import RegisterForm, ProfileForm
from .recommend.service import recommend_profile

def home(request):
    featured=Job.objects.filter(is_active=True).order_by("-created_at")[:6]
    return render(request,"core/home.html",{"featured":featured,"job_count":Job.objects.filter(is_active=True).count()})

def register(request):
    if request.method=="POST":
        form=RegisterForm(request.POST)
        if form.is_valid():
            user=form.save(); login(request,user)
            messages.success(request,"Your account is ready. Complete your profile to improve recommendations.")
            return redirect("profile")
    else: form=RegisterForm()
    return render(request,"core/register.html",{"form":form})

@login_required
def dashboard(request):
    profile,_=CandidateProfile.objects.get_or_create(user=request.user)
    saved=SavedJob.objects.filter(candidate=request.user).select_related("job").order_by("-created_at")[:4]
    excluded=set(SavedJob.objects.filter(candidate=request.user).values_list("job__source_id", flat=True))
    excluded.update(JobInteraction.objects.filter(candidate=request.user).values_list("job__source_id", flat=True))
    ranked=recommend_profile(profile, k=6, exclude_ids=[item for item in excluded if item])
    job_map={str(job.source_id): job for job in Job.objects.filter(source_id__in=[item["job_id"] for item in ranked])}
    recommendations=[{"job": job_map[item["job_id"]], "score": item["score"], "reason": item.get("reason", "")} for item in ranked if item["job_id"] in job_map]
    filled=sum(bool((getattr(profile,name) or "").strip()) for name in ("headline","location","skills","education","experience","bio"))
    return render(request,"core/dashboard.html",{"profile":profile,"saved":saved,"recommendations":recommendations,"profile_percent":round(filled/6*100)})

def jobs(request):
    qs=Job.objects.filter(is_active=True)
    q=request.GET.get("q","").strip()
    location=request.GET.get("location","").strip()
    if q:
        qs=qs.filter(
            Q(title__icontains=q)
            | Q(company__icontains=q)
            | Q(description__icontains=q)
            | Q(skills__icontains=q)
        )
    if location:
        qs=qs.filter(location__icontains=location)
    total_count=qs.count()
    cards=[]
    for job in qs.order_by("-created_at")[:96]:
        brief=job_brief(job)
        fact_map={label.lower(): value for label, value in brief["facts"]}
        meta_parts=[]
        if job.company or job.location:
            meta_parts.extend(part for part in (job.company, job.location) if part)
        elif brief["subtitle"] and brief["subtitle"] != "From the research catalogue.":
            meta_parts.append(brief["subtitle"])
        if fact_map.get("seniority"):
            meta_parts.append(fact_map["seniority"])
        elif fact_map.get("experience"):
            meta_parts.append(fact_map["experience"])
        skills=brief["skills"]
        cards.append({
            "job": job,
            "meta": " · ".join(meta_parts),
            "skills": skills[:3],
            "extra_skills": max(0, len(skills) - 3),
        })
    return render(request,"core/jobs.html",{
        "cards": cards,
        "total_count": total_count,
        "q": q,
        "location": location,
    })

def _pieces(value):
    seen = []
    for piece in (value or "").replace(";", ",").split(","):
        token = piece.strip()
        if token and token.lower() not in {item.lower() for item in seen}:
            seen.append(token)
    return seen


def job_brief(job):
    facts = []
    prose = []
    skills = _pieces(job.skills)
    for line in (job.description or "").splitlines():
        text = line.strip()
        if not text:
            continue
        if ":" not in text:
            prose.append(text)
            continue
        label, value = text.split(":", 1)
        label, value = label.strip(), value.strip()
        if not value:
            continue
        if label.lower() == "skills":
            for token in _pieces(value):
                if token.lower() not in {item.lower() for item in skills}:
                    skills.append(token)
            continue
        if label.lower() == "contract" and (job.employment_type or "").strip().lower() == value.lower():
            continue
        facts.append((label, value))
    company = (job.company or "").strip()
    location = (job.location or "").strip()
    if company or location:
        subtitle = " · ".join(part for part in (company, location) if part)
    else:
        expertise = next((value for label, value in facts if label.lower() == "expertise"), "")
        if expertise:
            subtitle = expertise[:1].upper() + expertise[1:]
            facts = [(label, value) for label, value in facts if label.lower() != "expertise"]
        else:
            subtitle = "From the research catalogue."
    return {"facts": facts, "skills": skills, "about": "\n".join(prose), "subtitle": subtitle}


def job_detail(request,pk):
    job=get_object_or_404(Job,is_active=True,pk=pk)
    if request.user.is_authenticated:
        JobInteraction.objects.create(candidate=request.user,job=job,event_type="view")
    saved=request.user.is_authenticated and SavedJob.objects.filter(candidate=request.user,job=job).exists()
    return render(request,"core/job_detail.html",{"job":job,"saved":saved,**job_brief(job)})

@login_required
def toggle_save(request,pk):
    job=get_object_or_404(Job,pk=pk)
    saved,created=SavedJob.objects.get_or_create(candidate=request.user,job=job)
    if not created: saved.delete()
    JobInteraction.objects.create(candidate=request.user,job=job,event_type="save" if created else "unsave")
    messages.success(request,"Job saved." if created else "Job removed from saved list.")
    return redirect("job_detail",pk=pk)

@login_required
def profile(request):
    profile,_=CandidateProfile.objects.get_or_create(user=request.user)
    if request.method=="POST":
        form=ProfileForm(request.POST,instance=profile)
        if form.is_valid(): form.save(); messages.success(request,"Profile updated."); return redirect("profile")
    else: form=ProfileForm(instance=profile)
    return render(request,"core/profile.html",{"form":form})

@login_required
def saved_jobs(request):
    items=SavedJob.objects.filter(candidate=request.user).select_related("job").order_by("-created_at")
    return render(request,"core/saved_jobs.html",{"items":items})

def health(request):
    return JsonResponse({"status":"ok","service":"CareerMatch"})
