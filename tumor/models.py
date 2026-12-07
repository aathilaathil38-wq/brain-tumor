
from django.db import models
from django.contrib.auth.models import User


class PredictionHistory(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="tumor_predictions",
    )

    image = models.ImageField(
        upload_to="tumor_images/",
        blank=True,
        null=True,
    )

    prediction = models.CharField(
        max_length=50,
        default="Unknown",
    )

    confidence = models.FloatField(default=0.0)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.user.username} - {self.prediction}"

class PredictionHistory(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="tumor_predictions"
    )

    image = models.ImageField(
        upload_to="tumor_images/",
        blank=True,
        null=True
    )

    prediction = models.CharField(
        max_length=50,
        default="Unknown"
    )

    confidence = models.FloatField(default=0.0)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.user.username} - {self.prediction}"
