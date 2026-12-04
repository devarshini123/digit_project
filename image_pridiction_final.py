# ==========================================
# 1. Import Libraries
# ==========================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageFilter
from pathlib import Path


# ==========================================
# 2. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_ann_model.keras"

# Set this to the image you want to recognize.
image_path = BASE_DIR / "digitt.png"


# ==========================================
# 3. Convert Foreground to an MNIST Image
# ==========================================

def to_mnist_canvas(foreground):
    """Crop, resize, and center a white-on-black foreground image."""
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
# 4. Build General Preprocessing Views
# ==========================================

def build_preprocessing_views(rgb_image):
    """Create content-based foreground views without using filenames or labels."""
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

    # Several local and border-relative thresholds help with uneven lighting,
    # paper texture, thin strokes, and dark backgrounds.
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

    # Color-sensitive views complement grayscale when ink color differs from
    # the page, while the grayscale views continue to support pencil/black ink.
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
        # A tiny colored mark should not be enlarged and treated as the digit.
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
            "Could not extract foreground. Try an image with a clearer digit."
        )

    return names, np.stack(inputs), background_level, color_ink_evidence


# ==========================================
# 5. Load the Model and Image
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not image_path.exists():
    raise FileNotFoundError(
        f"Image not found: {image_path}\n"
        "Put digit.png beside this script or update image_path."
    )

model = tf.keras.models.load_model(MODEL_PATH)
original_img = Image.open(image_path).convert("RGB")

print("Model loaded successfully!")
print("Image:", image_path.name)
print("Image size:", original_img.size)


# ==========================================
# 6. Predict Each Preprocessing View
# ==========================================

view_names, model_inputs, background_level, color_ink_evidence = build_preprocessing_views(
    original_img
)

print("Estimated background brightness:", round(background_level, 2))
print("Preprocessing views:", len(view_names))

all_probabilities = model.predict(model_inputs, verbose=0)

# Combine independent preprocessing views so one overconfident mistake cannot
# decide the result. Color views receive more weight only when image pixels
# show colored ink against a mostly neutral border.
prediction = np.mean(all_probabilities, axis=0)
color_indices = [
    index for index, name in enumerate(view_names)
    if name.startswith("color-") or name.endswith("-dominance")
]

if color_ink_evidence and color_indices:
    color_prediction = np.mean(all_probabilities[color_indices], axis=0)
    prediction = 0.20 * prediction + 0.80 * color_prediction
    print("Colored foreground detected; combining color-aware views.")

predicted_digit = int(np.argmax(prediction))
matching_views = [
    index for index, probabilities in enumerate(all_probabilities)
    if int(np.argmax(probabilities)) == predicted_digit
]
if matching_views:
    best_index = max(
        matching_views,
        key=lambda index: float(np.max(all_probabilities[index]))
    )
else:
    best_index = int(np.argmax(np.max(all_probabilities, axis=1)))

image_array = model_inputs[best_index:best_index + 1]
print("Displayed preprocessing view:", view_names[best_index])


# ==========================================
# 7. Display the Image Given to the ANN
# ==========================================

plt.figure(figsize=(5, 5))
plt.imshow(image_array[0], cmap="gray", vmin=0, vmax=1)
plt.title(f"Final 28 x 28 ANN Input ({view_names[best_index]})")
plt.axis("off")
plt.colorbar()
plt.show()

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_array[0], cmap="gray", vmin=0, vmax=1)
plt.title("Selected 28 x 28 Input")
plt.axis("off")

plt.tight_layout()
plt.show()


# ==========================================
# 8. Display Prediction
# ==========================================

for digit, probability in enumerate(prediction):
    print(f"Digit {digit}: {probability * 100:.2f}%")

confidence = float(np.max(prediction) * 100)

print("\nPredicted Digit:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")

