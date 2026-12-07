from django.urls import path
from . import views

app_name = "tumor"

urlpatterns = [
    path("", views.home, name="home"),
    path("about/", views.about, name="about"),

    path("register/", views.register, name="register"),
    path("login/", views.login, name="login"),
    path("logout/", views.logout, name="logout"),

    path("prediction/", views.prediction, name="prediction"),
    path("history/", views.history, name="history"),
]