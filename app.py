# ==========================================
# Digit Recognition Upload App
# ==========================================

from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError


# ==========================================
# 1. App and Project Settings
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATHS = {
    "CNN": BASE_DIR / "models" / "mnist_cnn_model.keras",
    "ANN": BASE_DIR / "mnist_ann_model.keras",
}

st.set_page_config(
    page_title="Digit Recognition",
    page_icon="✍️",
    layout="centered"
)


# ==========================================
# 2. Read Uploaded Images
# ==========================================

def open_uploaded_image(uploaded_file):
    """Open an upload, dropping only corrupted optional PNG metadata if needed."""
    data = uploaded_file.getvalue()

    try:
        with Image.open(BytesIO(data)) as source:
            return source.convert("RGB")
    except UnidentifiedImageError as original_error:
        signature = b"\x89PNG\r\n\x1a\n"
        if not data.startswith(signature):
            raise ValueError(
                "This file is not a readable image. Try saving it as PNG or JPEG."
            ) from original_error

        repaired = bytearray(signature)
        offset = len(signature)
        found_end = False

        while offset + 12 <= len(data):
            chunk_length = int.from_bytes(data[offset:offset + 4], "big")
            chunk_end = offset + 12 + chunk_length

            if chunk_end > len(data):
                raise ValueError("The uploaded PNG is incomplete.")

            chunk_type = data[offset + 4:offset + 8]
            data_end = offset + 8 + chunk_length
            stored_crc = int.from_bytes(data[data_end:chunk_end], "big")
            actual_crc = zlib.crc32(data[offset + 4:data_end]) & 0xFFFFFFFF

            if actual_crc == stored_crc:
                repaired.extend(data[offset:chunk_end])
            elif chunk_type[0] & 0x20:
                # Damaged ancillary metadata is optional; pixel data is kept.
                pass
            else:
                raise ValueError(
                    "The uploaded PNG has damaged image data. "
                    "Please save it again as PNG."
                )

            offset = chunk_end
            if chunk_type == b"IEND":
                found_end = True
                break

        if not found_end:
            raise ValueError("The uploaded PNG is missing its end marker.")

        with Image.open(BytesIO(repaired)) as source:
            return source.convert("RGB")


# ==========================================
# 3. Convert Foreground to an MNIST Image
# ==========================================

def to_mnist_canvas(foreground):
    """Crop, resize, and center white foreground on a black 28x28 canvas."""
    foreground = np.clip(foreground.astype(np.float32), 0, 1)
    foreground[foreground < 0.06] = 0

    if not np.any(foreground):
        return None

    height, width = foreground.shape
    rows, cols = np.indices(foreground.shape)
    weights = foreground.ravel().astype(np.float64)
    total_weight = weights.sum()

    def weighted_bound(coordinates, fraction):
        order = np.argsort(coordinates)
        cumulative = np.cumsum(weights[order])
        index = min(
            np.searchsorted(cumulative, fraction * total_weight),
            len(order) - 1
        )
        return int(coordinates[order[index]])

    left = weighted_bound(cols.ravel(), 0.004)
    right = weighted_bound(cols.ravel(), 0.996) + 1
    top = weighted_bound(rows.ravel(), 0.004)
    bottom = weighted_bound(rows.ravel(), 0.996) + 1

    pad_x = max(2, int((right - left) * 0.05))
    pad_y = max(2, int((bottom - top) * 0.05))

    left = max(0, left - pad_x)
    right = min(width, right + pad_x)
    top = max(0, top - pad_y)
    bottom = min(height, bottom + pad_y)

    digit = np.uint8(
        np.clip(foreground[top:bottom, left:right] * 255, 0, 255)
    )

    digit_img = Image.fromarray(digit)
    digit_img.thumbnail((20, 20), Image.Resampling.LANCZOS)
    digit_img = ImageOps.autocontrast(digit_img, cutoff=0)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(
        digit_img,
        ((28 - digit_img.width) // 2, (28 - digit_img.height) // 2)
    )

    canvas_array = np.asarray(canvas, dtype=np.float32)
    mass = float(canvas_array.sum())

    if mass > 0:
        y_coords, x_coords = np.indices((28, 28))
        center_x = float((x_coords * canvas_array).sum() / mass)
        center_y = float((y_coords * canvas_array).sum() / mass)

        shift_x = int(round(13.5 - center_x))
        shift_y = int(round(13.5 - center_y))

        shifted = np.zeros_like(canvas_array)

        source_x0 = max(0, -shift_x)
        source_x1 = min(28, 28 - shift_x)
        source_y0 = max(0, -shift_y)
        source_y1 = min(28, 28 - shift_y)

        target_x0 = max(0, shift_x)
        target_x1 = min(28, 28 + shift_x)
        target_y0 = max(0, shift_y)
        target_y1 = min(28, 28 + shift_y)

        shifted[target_y0:target_y1, target_x0:target_x1] = canvas_array[
            source_y0:source_y1,
            source_x0:source_x1
        ]
        canvas_array = shifted

    return (canvas_array / 255.0).astype(np.float32)


# ==========================================
# 4. Generate General Preprocessing Views
# ==========================================

def build_preprocessing_views(rgb_image, camera_capture=False):
    """Create several image-driven views without using a filename or label."""
    rgb = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8)
    gray_image = ImageOps.grayscale(rgb_image)
    gray = np.asarray(gray_image, dtype=np.float32)

    height, width = gray.shape
    band = max(2, min(height, width) // 40)

    border_gray = np.concatenate([
        gray[:band, :].ravel(),
        gray[-band:, :].ravel(),
        gray[:, :band].ravel(),
        gray[:, -band:].ravel()
    ])
    background_level = float(np.median(border_gray))

    if camera_capture:
        # Camera exposure can make white paper look gray. Infer polarity from
        # the dark/light tails relative to the border instead of a fixed 127.
        inner_gray = gray[
            int(height * 0.10):int(height * 0.90),
            int(width * 0.10):int(width * 0.90)
        ]
        dark_ink_score = background_level - float(
            np.percentile(inner_gray, 0.5)
        )
        light_ink_score = float(
            np.percentile(inner_gray, 99.5)
        ) - background_level
        light_background = dark_ink_score >= light_ink_score
    else:
        # Keep the upload flow's existing behavior unchanged.
        light_background = background_level >= 127

    local_radius = max(8, min(height, width) * 0.025)
    local_background = np.asarray(
        gray_image.filter(ImageFilter.GaussianBlur(radius=local_radius)),
        dtype=np.float32
    )

    if light_background:
        local_contrast = np.clip(local_background - gray, 0, 255)
        border_contrast = np.clip(background_level - gray, 0, 255)
        global_foreground = 1.0 - gray / 255.0
    else:
        local_contrast = np.clip(gray - local_background, 0, 255)
        border_contrast = np.clip(gray - background_level, 0, 255)
        global_foreground = gray / 255.0

    views = [("global", global_foreground)]

    for threshold in (10, 18, 28, 40):
        strong = max(
            threshold + 1.0,
            float(np.percentile(local_contrast, 99.7))
        )
        foreground = np.clip(
            (local_contrast - threshold) / (strong - threshold),
            0,
            1
        )
        views.append((f"local-{threshold}", foreground))

    for threshold in (20, 45, 75):
        strong = max(
            threshold + 1.0,
            float(np.percentile(border_contrast, 99.7))
        )
        foreground = np.clip(
            (border_contrast - threshold) / (strong - threshold),
            0,
            1
        )
        views.append((f"border-{threshold}", foreground))

    rgb_float = rgb.astype(np.float32)
    channel_max = rgb_float.max(axis=2)
    channel_min = rgb_float.min(axis=2)
    saturation = np.clip((channel_max - channel_min - 25) / 120, 0, 1)

    if float(np.mean(saturation > 0)) >= 0.0005:
        views.append(("color-saturation", saturation))

    border_rgb = np.concatenate([
        rgb[:band, :, :].reshape(-1, 3),
        rgb[-band:, :, :].reshape(-1, 3),
        rgb[:, :band, :].reshape(-1, 3),
        rgb[:, -band:, :].reshape(-1, 3)
    ]).astype(np.float32)

    border_color = np.median(border_rgb, axis=0)
    color_distance = np.sqrt(
        np.sum((rgb_float - border_color) ** 2, axis=2)
    )
    color_distance = np.clip((color_distance - 30) / 180, 0, 1)

    if float(np.mean(color_distance > 0)) >= 0.0005:
        views.append(("color-distance", color_distance))

    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)

    color_masks = [
        ("red-dominance", (red > 60) & (red > green * 1.35) & (red > blue * 1.15)),
        ("green-dominance", (green > 60) & (green > red * 1.15) & (green > blue * 1.15)),
        ("blue-dominance", (blue > 60) & (blue > red * 1.35) & (blue > green * 1.15)),
    ]

    for name, color_mask in color_masks:
        coverage = float(color_mask.mean())
        if 0.0005 <= coverage <= 0.40:
            views.append((name, color_mask.astype(np.float32)))

    border_saturation = np.concatenate([
        (rgb[:band].max(axis=2) - rgb[:band].min(axis=2)).ravel(),
        (rgb[-band:].max(axis=2) - rgb[-band:].min(axis=2)).ravel(),
        (rgb[:, :band].max(axis=2) - rgb[:, :band].min(axis=2)).ravel(),
        (rgb[:, -band:].max(axis=2) - rgb[:, -band:].min(axis=2)).ravel(),
    ])

    inner_saturation = channel_max[
        int(height * 0.15):int(height * 0.85),
        int(width * 0.15):int(width * 0.85)
    ] - channel_min[
        int(height * 0.15):int(height * 0.85),
        int(width * 0.15):int(width * 0.85)
    ]

    color_ink_evidence = (
        float(np.median(border_saturation)) < 20 and
        float(np.percentile(inner_saturation, 99)) > 50
    )

    names = []
    inputs = []

    for name, foreground in views:
        mnist_image = to_mnist_canvas(foreground)
        if mnist_image is not None:
            names.append(name)
            inputs.append(mnist_image)

    if not inputs:
        raise ValueError(
            "Could not extract foreground. Try a clearer image with one digit."
        )

    return names, np.stack(inputs), background_level, color_ink_evidence


# ==========================================
# 5. Load the Model Once
# ==========================================

@st.cache_resource
def load_model(model_path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} was not found. Train that model first."
        )
    return tf.keras.models.load_model(path)


# ==========================================
# 6. Upload Screen
# ==========================================

st.title("Handwritten Digit Recognition")
st.write(
    "Upload an image or take a picture of one handwritten digit. "
    "The model will prepare it and show its prediction."
)

st.caption(
    "For best results, use one clearly visible digit with space around it."
)

input_mode = st.radio(
    "Choose how to provide the image",
    ["Upload image", "Camera"],
    horizontal=True
)

selected_model = st.selectbox(
    "Choose the trained model",
    ["CNN", "ANN"],
    help="CNN is selected by default. Choose ANN to compare its prediction."
)

selected_file = None
camera_mode = input_mode == "Camera"

if camera_mode:
    st.write(
        "Place one handwritten digit near the center of white paper. "
        "Keep the paper mostly inside the camera view and take a picture."
    )
    selected_file = st.camera_input("Take a picture")
else:
    selected_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "webp"]
    )

if selected_file is not None:
    try:
        original_image = open_uploaded_image(selected_file)
        processing_image = original_image

        if camera_mode:
            # Use the center 80% of the captured frame so room edges are less
            # likely to affect background estimation. Ask the user to center
            # the digit on the paper.
            image_width, image_height = original_image.size
            x_margin = int(image_width * 0.10)
            y_margin = int(image_height * 0.10)
            processing_image = original_image.crop((
                x_margin,
                y_margin,
                image_width - x_margin,
                image_height - y_margin
            ))

        with st.spinner("Preparing the image and running the model..."):
            names, model_inputs, background_level, color_evidence = (
                build_preprocessing_views(
                    processing_image,
                    camera_capture=camera_mode
                )
            )

            model_path = MODEL_PATHS[selected_model]
            model = load_model(str(model_path))
            model_inputs_for_model = model_inputs

            if selected_model == "CNN":
                model_inputs_for_model = model_inputs[..., np.newaxis]

            view_probabilities = model.predict(
                model_inputs_for_model,
                verbose=0
            )

            probabilities = np.mean(view_probabilities, axis=0)
            color_indices = [
                index for index, name in enumerate(names)
                if name.startswith("color-") or name.endswith("-dominance")
            ]

            if color_evidence and color_indices:
                color_probabilities = np.mean(
                    view_probabilities[color_indices], axis=0
                )
                probabilities = (
                    0.20 * probabilities + 0.80 * color_probabilities
                )

            predicted_digit = int(np.argmax(probabilities))
            matching_views = [
                index for index, view in enumerate(view_probabilities)
                if int(np.argmax(view)) == predicted_digit
            ]

            if matching_views:
                best_index = max(
                    matching_views,
                    key=lambda index: float(np.max(view_probabilities[index]))
                )
            else:
                best_index = int(
                    np.argmax(np.max(view_probabilities, axis=1))
                )

            confidence = float(np.max(probabilities) * 100)

        st.success(f"{selected_model} prediction: {predicted_digit}")
        st.metric("Model confidence", f"{confidence:.2f}%")

        left_col, right_col = st.columns(2)

        with left_col:
            caption = "Camera capture" if camera_mode else "Uploaded image"
            st.image(original_image, caption=caption, use_container_width=True)

        with right_col:
            processed = np.uint8(
                np.clip(model_inputs[best_index] * 255, 0, 255)
            )
            st.image(
                processed,
                caption=f"28 × 28 model input ({names[best_index]})",
                clamp=True,
                use_container_width=True
            )

        st.subheader("Scores for each digit")
        st.bar_chart(
            {
                "Probability (%)": {
                    str(digit): round(float(value * 100), 2)
                    for digit, value in enumerate(probabilities)
                }
            }
        )

        st.caption(
            "The confidence is the model's score for this prediction; "
            "it is not a guarantee of correctness."
        )

    except Exception as error:
        st.error(f"Could not process this image: {error}")

