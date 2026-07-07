from django.db import models

# Create your models here.
class Guess(models.Model):
    ip = models.TextField()