from django.db import models
from django.contrib.auth.models import User

class CandidateProfile(models.Model):
    user=models.OneToOneField(User,on_delete=models.CASCADE,related_name="candidate_profile")
    headline=models.CharField(max_length=180,blank=True)
    location=models.CharField(max_length=120,blank=True)
    skills=models.TextField(blank=True,help_text="Separate skills with commas")
    education=models.TextField(blank=True)
    experience=models.TextField(blank=True)
    bio=models.TextField(blank=True)
    created_at=models.DateTimeField(auto_now_add=True)
    updated_at=models.DateTimeField(auto_now=True)
    def __str__(self): return self.user.get_full_name() or self.user.username

class Job(models.Model):
    source_id=models.CharField(max_length=120,unique=True)
    title=models.CharField(max_length=255)
    company=models.CharField(max_length=255,blank=True)
    location=models.CharField(max_length=180,blank=True)
    description=models.TextField(blank=True)
    skills=models.TextField(blank=True)
    employment_type=models.CharField(max_length=100,blank=True)
    source_url=models.URLField(blank=True)
    is_active=models.BooleanField(default=True)
    created_at=models.DateTimeField(auto_now_add=True)
    def __str__(self): return self.title

class JobInteraction(models.Model):
    candidate=models.ForeignKey(User,on_delete=models.CASCADE,related_name="job_interactions")
    job=models.ForeignKey(Job,on_delete=models.CASCADE,related_name="interactions")
    event_type=models.CharField(max_length=30,default="view")
    created_at=models.DateTimeField(auto_now_add=True)
    class Meta:
        indexes=[models.Index(fields=["candidate","job"]),models.Index(fields=["created_at"])]
    def __str__(self): return f"{self.candidate_id}:{self.job_id}:{self.event_type}"

class SavedJob(models.Model):
    candidate=models.ForeignKey(User,on_delete=models.CASCADE,related_name="saved_jobs")
    job=models.ForeignKey(Job,on_delete=models.CASCADE)
    created_at=models.DateTimeField(auto_now_add=True)
    class Meta:
        constraints=[models.UniqueConstraint(fields=["candidate","job"],name="unique_saved_job")]
