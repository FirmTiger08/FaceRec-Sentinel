from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views

router = DefaultRouter()
router.register(r'api/people', views.PersonViewSet)

urlpatterns = [
    path('', views.index, name='home'),
    path('manifest/', views.dashboard, name='dashboard'),
    path('enroll/', views.enroll, name='enroll'),
    path('delete/<int:pk>/', views.delete_person, name='delete_person'),
    path('launch/', views.launch_recognition, name='launch_recognition'),
    path('', include(router.urls)),
]
