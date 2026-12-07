from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import path
from underwriter import views as uw_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", uw_views.dashboard_view, name="dashboard"),
    path("login/", auth_views.LoginView.as_view(template_name="registration/login.html"), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("register/", uw_views.register_view, name="register"),
    path("decision/<int:app_id>/", uw_views.record_officer_decision, name="record_decision"),
    # [CHG-6d] CSV export route for decision history audit log
    path("export/csv/", uw_views.export_decisions_csv, name="export_csv"),
    path("bulk/sample-csv/", uw_views.download_sample_csv, name="download_sample_csv"),
    path("bulk/predict/", uw_views.bulk_predict_csv, name="bulk_predict_csv"),
]