from django.urls import path
from django.contrib.auth import views as auth_views
from . import views
from .forms import CareerLoginForm
from .research.views import research_figure, research_lab
urlpatterns=[
 path("",views.home,name="home"),
 path("register/",views.register,name="register"),
 path("login/",auth_views.LoginView.as_view(template_name="core/login.html",authentication_form=CareerLoginForm),name="login"),
 path("logout/",auth_views.LogoutView.as_view(),name="logout"),
 path("dashboard/",views.dashboard,name="dashboard"),
 path("jobs/",views.jobs,name="jobs"),
 path("jobs/<int:pk>/",views.job_detail,name="job_detail"),
 path("jobs/<int:pk>/save/",views.toggle_save,name="toggle_save"),
 path("profile/",views.profile,name="profile"),
 path("saved/",views.saved_jobs,name="saved_jobs"),
 path("health/",views.health,name="health"),
 path("findings/",research_lab,name="research_lab"),
 path("research/",research_lab,name="research_alias"),
 path("research/figures/<str:name>/",research_figure,name="research_figure"),
]
