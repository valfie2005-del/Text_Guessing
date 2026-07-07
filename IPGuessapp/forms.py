from django import forms
from .models import Guess

class GuessForm(forms.ModelForm):

    class Meta:
        model = Guess
        fields = "__all__"

        widgets = {
            "ip": forms.Textarea(attrs={
                "class": "form-control",
                "placeholder": "Type or paste your text here...",
                "rows": 8
            })
        }