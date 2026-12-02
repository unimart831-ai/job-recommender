from django.contrib import admin
from .models import CandidateProfile, Job, JobInteraction, SavedJob
@admin.register(CandidateProfile)
class CandidateProfileAdmin(admin.ModelAdmin):
    list_display=("user","headline","location","updated_at")
    search_fields=("user__username","user__email","skills","headline")
@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display=("title","company","location","is_active")
    list_filter=("is_active","employment_type")
    search_fields=("title","company","description","skills")
@admin.register(JobInteraction)
class JobInteractionAdmin(admin.ModelAdmin):
    list_display=("candidate","job","event_type","created_at")
    list_filter=("event_type","created_at")
@admin.register(SavedJob)
class SavedJobAdmin(admin.ModelAdmin):
    list_display=("candidate","job","created_at")
