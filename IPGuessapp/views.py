from django.shortcuts import render, redirect
from .forms import GuessForm
from django.shortcuts import get_object_or_404
from .models import Guess

import pickle
import os

# Get project base directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Load ML files once when Django starts
clf = pickle.load(open(os.path.join(BASE_DIR, "ML", "20newsgroups.pickle"), "rb"))

vectorizer = pickle.load(open(
    os.path.join(BASE_DIR, "ML", "20newsgroups_fitted_vectorizer.pickle"), "rb"
))

target_names = pickle.load(open(
    os.path.join(BASE_DIR, "ML", "20newsgroups_target_names.pickle"), "rb"
))


def guessFromViews(request):
    form = GuessForm()
    prediction = None

    if request.method == "POST":
        form = GuessForm(request.POST)

        if form.is_valid():

            # Get text entered by user
            input_text = form.cleaned_data["ip"]

            # Predict
            text_vec = vectorizer.transform([input_text])
            pred = clf.predict(text_vec)
            prediction = target_names[pred[0]]

            # Save input in database
            form.save()

    context = {
        "form": form,
        "prediction": prediction
    }

    return render(request, "text.html", context)


def showView(request):
    obj = Guess.objects.all()
    return render(request, "show.html", {"obj": obj})

def deleteView(request, pk):
    obj = get_object_or_404(Guess, pk=pk)

    if request.method == "POST":
        obj.delete()
        return redirect("show_url")

    return render(request, "delete.html", {"obj": obj})