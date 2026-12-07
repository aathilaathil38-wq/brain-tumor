

from pathlib import Path
import uuid

import numpy as np
import tensorflow as tf

from PIL import Image, ImageDraw, UnidentifiedImageError

from django.conf import settings
from django.contrib.auth import (
    login as auth_login,
    logout as auth_logout,
)
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import (
    AuthenticationForm,
    UserCreationForm,
)
from django.shortcuts import render, redirect

from .models import PredictionHistory


# ==================================================
# MODEL SETTINGS
# ==================================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "model"
    / "brain_tumor_class.keras"
)

IMAGE_SIZE = (128, 128)
MAX_IMAGE_SIZE = 10 * 1024 * 1024

_model = None


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

def get_model():
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        _model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False,
        )

    return _model


# ==================================================
# CREATE GRAD-CAM WITH CIRCULAR HIGHLIGHT
# ==================================================

def create_gradcam_overlay(model, original_image, input_array):
    """
    Create a colored Grad-CAM overlay with a red circle
    around the strongest activation region.
    """

    try:
        conv_layer = model.get_layer("last_conv")
    except ValueError as exc:
        raise ValueError(
            "Model-la 'last_conv' layer illai. "
            "Ungal model-oda actual convolution layer name use pannunga."
        ) from exc

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            conv_layer.output,
            model.output,
        ],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            input_array,
            training=False,
        )

        # Assumes one sigmoid output where 1 = Tumor
        tumor_score = predictions[:, 0]

    gradients = tape.gradient(
        tumor_score,
        conv_outputs,
    )

    if gradients is None:
        raise ValueError(
            "Grad-CAM gradients calculate panna mudiyavillai."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1,
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = float(
        tf.reduce_max(heatmap).numpy()
    )

    if max_value <= 1e-8:
        raise ValueError(
            "Grad-CAM activation map empty-a irukku."
        )

    heatmap = heatmap / max_value

    # Resize heatmap to original MRI dimensions
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        size=(
            original_image.height,
            original_image.width,
        ),
        method="bilinear",
    ).numpy().squeeze()

    heatmap = np.clip(
        heatmap,
        0.0,
        1.0,
    )

    # Create blue-yellow-red heatmap
    red = np.clip(
        1.5 - np.abs(4 * heatmap - 3),
        0,
        1,
    )

    green = np.clip(
        1.5 - np.abs(4 * heatmap - 2),
        0,
        1,
    )

    blue = np.clip(
        1.5 - np.abs(4 * heatmap - 1),
        0,
        1,
    )

    colored_heatmap = np.stack(
        [red, green, blue],
        axis=-1,
    )

    # Preserve the original MRI appearance
    original_array = (
        np.asarray(
            original_image.convert("RGB"),
            dtype=np.float32,
        ) / 255.0
    )

    # Blend color into stronger activation regions
    alpha = (
        np.clip(
            (heatmap - 0.20) / 0.65,
            0,
            1,
        ) * 0.55
    )[..., np.newaxis]

    overlay_array = (
        original_array * (1 - alpha)
        + colored_heatmap * alpha
    )

    overlay_array = np.clip(
        overlay_array * 255,
        0,
        255,
    ).astype(np.uint8)

    overlay_image = Image.fromarray(
        overlay_array
    ).convert("RGB")

    draw = ImageDraw.Draw(overlay_image)

    # Find strongest activation region
    threshold = max(
        0.50,
        float(np.percentile(heatmap, 90)),
    )

    active_y, active_x = np.where(
        heatmap >= threshold
    )

    if len(active_x) > 0:
        width, height = original_image.size

        x_min = int(active_x.min())
        x_max = int(active_x.max())
        y_min = int(active_y.min())
        y_max = int(active_y.max())

        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        radius = max(
            18,
            int(
                max(
                    x_max - x_min,
                    y_max - y_min,
                ) * 0.65
            ),
        )

        left = max(0, center_x - radius)
        top = max(0, center_y - radius)
        right = min(width - 1, center_x + radius)
        bottom = min(height - 1, center_y + radius)

        # Draw red circular activation highlight
        draw.ellipse(
            (left, top, right, bottom),
            outline=(255, 45, 75),
            width=max(2, width // 100),
        )

    # Save Grad-CAM image
    output_dir = (
        Path(settings.MEDIA_ROOT)
        / "gradcam_results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = f"gradcam_{uuid.uuid4().hex}.png"

    overlay_image.save(
        output_dir / filename
    )

    return (
        f"{settings.MEDIA_URL.rstrip('/')}"
        f"/gradcam_results/{filename}"
    )


# ==================================================
# HOME
# ==================================================

def home(request):
    return render(request, "home.html")


# ==================================================
# ABOUT
# ==================================================

def about(request):
    return render(request, "about.html")


# ==================================================
# REGISTER
# ==================================================

def register(request):
    if request.user.is_authenticated:
        return redirect("tumor:home")

    if request.method == "POST":
        form = UserCreationForm(request.POST)

        if form.is_valid():
            form.save()
            return redirect("tumor:login")

    else:
        form = UserCreationForm()

    return render(
        request,
        "register.html",
        {"form": form},
    )


# ==================================================
# LOGIN
# ==================================================

def login(request):
    if request.user.is_authenticated:
        return redirect("tumor:home")

    if request.method == "POST":
        form = AuthenticationForm(
            request,
            data=request.POST,
        )

        if form.is_valid():
            user = form.get_user()

            auth_login(request, user)

            next_url = (
                request.POST.get("next")
                or request.GET.get("next")
            )

            # Only allow a local redirect
            if (
                next_url
                and next_url.startswith("/")
                and not next_url.startswith("//")
                and "\\" not in next_url
            ):
                return redirect(next_url)

            return redirect("tumor:home")

    else:
        form = AuthenticationForm(request)

    return render(
        request,
        "login.html",
        {"form": form},
    )


# ==================================================
# LOGOUT
# ==================================================

@login_required(login_url="/login/")
def logout(request):
    if request.method == "POST":
        auth_logout(request)
        return redirect("tumor:login")

    return redirect("tumor:home")


# ==================================================
# MRI PREDICTION
# ==================================================

@login_required(login_url="/login/")
def prediction(request):
    context = {}

    if request.method != "POST":
        return render(
            request,
            "prediction.html",
            context,
        )

    uploaded_file = request.FILES.get("image")

    if not uploaded_file:
        context["error"] = (
            "Please upload a brain MRI image."
        )

        return render(
            request,
            "prediction.html",
            context,
        )

    if uploaded_file.size > MAX_IMAGE_SIZE:
        context["error"] = (
            "Image size must be below 10 MB."
        )

        return render(
            request,
            "prediction.html",
            context,
        )

    try:
        # Validate uploaded image
        uploaded_file.seek(0)

        with Image.open(uploaded_file) as check_image:
            check_image.verify()

        # Read the original MRI
        uploaded_file.seek(0)

        with Image.open(uploaded_file) as image_file:
            original_image = image_file.convert("RGB")

        # Preprocessing must match model training
        resized_image = original_image.resize(
            IMAGE_SIZE
        )

        image_array = (
            np.asarray(
                resized_image,
                dtype=np.float32,
            ) / 255.0
        )

        input_array = np.expand_dims(
            image_array,
            axis=0,
        )

        # Load trained model
        model = get_model()

        # Run prediction
        output = np.asarray(
            model.predict(
                input_array,
                verbose=0,
            )
        )

        if output.size != 1:
            raise ValueError(
                "This code requires a binary sigmoid "
                "model with one output."
            )

        tumor_probability = float(
            output.reshape(-1)[0]
        )

        if not np.isfinite(tumor_probability):
            raise ValueError(
                "The model returned an invalid prediction."
            )

        tumor_probability = float(
            np.clip(
                tumor_probability,
                0.0,
                1.0,
            )
        )

        # Expected training labels:
        # Normal = 0
        # Tumor = 1
        if tumor_probability >= 0.5:
            predicted_class = "Tumor"
            confidence_percent = tumor_probability * 100
        else:
            predicted_class = "Normal"
            confidence_percent = (
                1.0 - tumor_probability
            ) * 100

        confidence_percent = round(
            confidence_percent,
            2,
        )

        # Save uploaded original MRI and prediction
        uploaded_file.seek(0)

        history_record = PredictionHistory.objects.create(
            user=request.user,
            image=uploaded_file,
            prediction=predicted_class,
            confidence=confidence_percent,
        )

        # Context for prediction.html
        context = {
            "result": predicted_class,
            "prediction": predicted_class,
            "confidence": confidence_percent,

            "uploaded_image": (
                history_record.image.url
                if history_record.image
                else None
            ),

            "uploaded_image_url": (
                history_record.image.url
                if history_record.image
                else None
            ),

            "prediction_record": history_record,
        }

        # Generate Grad-CAM only for Tumor predictions
        if predicted_class == "Tumor":
            try:
                gradcam_url = create_gradcam_overlay(
                    model,
                    original_image,
                    input_array,
                )

                context["gradcam_image_url"] = gradcam_url

            except Exception as exc:
                print(
                    "Grad-CAM generation error:",
                    exc,
                )

                context["localization_error"] = (
                    "Prediction completed, but Grad-CAM "
                    "could not be generated. Check the model's "
                    "convolutional layer and gradient compatibility."
                )

    except FileNotFoundError as exc:
        context["error"] = str(exc)

    except (UnidentifiedImageError, OSError):
        context["error"] = (
            "Invalid image. Upload a valid JPG, PNG or BMP image."
        )

    except Exception as exc:
        print("Prediction error:", exc)

        context["error"] = (
            f"Prediction failed: {exc}"
        )

    return render(
        request,
        "prediction.html",
        context,
    )


# ==================================================
# PREDICTION HISTORY
# ==================================================

@login_required(login_url="/login/")
def history(request):
    predictions = PredictionHistory.objects.filter(
        user=request.user,
    ).order_by("-created_at")

    return render(
        request,
        "history.html",
        {
            "predictions": predictions,
            "records": predictions,
        },
    )


# ==================================================
# URL NAME COMPATIBILITY
# ==================================================

home_view = home
about_view = about
login_view = login
register_view = register
logout_view = logout
prediction_view = prediction
history_view = history
