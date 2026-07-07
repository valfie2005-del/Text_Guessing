from django.urls import path
from . import views

urlpatterns = [
    path('', views.guessFromViews, name='guess_url'),
    path('show/', views.showView, name='show_url'),
    path('delete/<int:pk>/', views.deleteView, name='delete_url'),
]