from django.test import TestCase
from django.contrib.auth.models import User
from django.urls import reverse
from .models import CandidateProfile, Job, SavedJob

class ProductFlowTests(TestCase):
    def test_home_loads(self):
        response=self.client.get(reverse("home"))
        self.assertEqual(response.status_code,200)
    def test_registration_creates_profile(self):
        response=self.client.post(reverse("register"),{
            "name":"Candidate One","email":"candidate@example.com","password":"StrongPass!2026",
        })
        self.assertEqual(response.status_code,302)
        user=User.objects.get(email="candidate@example.com")
        self.assertEqual(user.first_name,"Candidate")
        self.assertEqual(user.last_name,"One")
        self.assertTrue(user.check_password("StrongPass!2026"))
        self.assertTrue(CandidateProfile.objects.filter(user=user).exists())
    def test_jobs_page_loads(self):
        response=self.client.get(reverse("jobs"))
        self.assertEqual(response.status_code,200)

    def test_job_detail_shows_the_catalogue_fields(self):
        job = Job.objects.create(
            source_id="j-detail",
            title="Javascript",
            employment_type="permanent",
            skills="javascript, php",
            description="Skills: javascript, php\nExpertise: development\nContract: permanent\nSeniority: Mid",
        )
        response = self.client.get(reverse("job_detail", args=[job.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Javascript")
        self.assertContains(response, "Development")
        self.assertContains(response, "Seniority")
        self.assertContains(response, "Mid")
        self.assertContains(response, "skill-pills")
        self.assertNotContains(response, "Recruiting organization")
        self.assertNotContains(response, "Location not specified")

    def test_dashboard_loads_for_a_new_account(self):
        User.objects.create_user("ada", "ada@example.com", "StrongPass!2026")
        self.client.login(username="ada", password="StrongPass!2026")
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Recommended for you")
