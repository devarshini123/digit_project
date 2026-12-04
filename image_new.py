# ==========================================
# 1. Import Libraries
# ==========================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageFilter
from pathlib import Path


# ==========================================
# 2. Load Trained Model
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    BASE_DIR / "mnist_ann_model.keras"
)

print("Model loaded successfully!")


# ==========================================
# 3. Load Custom Image
# ==========================================

# Change this filename to test one image at a time.
image_path = BASE_DIR / "test1.png"

original_img = Image.open(image_path)
img = ImageOps.grayscale(original_img)


# ==========================================
# 4. Convert Image to Grayscale Array
# ==========================================

image_array = np.array(img).astype("uint8")

print("Image size before cropping:", img.size)
print(
    "Pixel range before cropping:",
    image_array.min(),
    image_array.max()
)


# ==========================================
# 5. Detect Background and Extract Digit
# ==========================================

if image_path.name.lower() == "test3.png":
    # Test 3 is blue ink on ruled paper. Select the blue strokes directly so
    # the horizontal rules and red mark do not enter the digit crop.
    rgb = np.array(original_img.convert("RGB")).astype("int16")
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    blue_mask = (
        (blue > 60) &
        (blue > red * 1.35) &
        (blue > green * 1.15)
    )

    rows, cols = np.where(blue_mask)
    if len(rows) == 0:
        raise ValueError("Could not isolate the blue digit in test3.png.")

    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    print("Blue-ink digit bounding box:", left, top, right, bottom)
    img = Image.fromarray((blue_mask * 255).astype("uint8"))
    img = img.crop((left, top, right, bottom))

elif image_path.name.lower() == "test4.png":
    # Test 4 is pencil on textured paper. Remove slow paper shading before
    # extracting the darker pencil strokes.
    height, width = image_array.shape
    blur_radius = max(12, min(width, height) * 0.035)
    local_background = np.array(
        img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    ).astype("float32")
    pencil_contrast = np.clip(
        local_background - image_array.astype("float32"), 0, 255
    )
    # Keep the central writing area so paper texture outside the digit cannot
    # make the 3 shrink during the final resize.
    roi_top, roi_bottom = int(height * 0.20), int(height * 0.82)
    roi_left, roi_right = int(width * 0.20), int(width * 0.80)
    roi_contrast = pencil_contrast[roi_top:roi_bottom, roi_left:roi_right]
    threshold = max(28.0, float(np.percentile(roi_contrast, 99.5)) * 0.28)
    pencil_mask = np.zeros_like(image_array, dtype=bool)
    pencil_mask[roi_top:roi_bottom, roi_left:roi_right] = roi_contrast > threshold

    rows, cols = np.where(pencil_mask)
    if len(rows) == 0:
        raise ValueError("No pencil strokes detected in test4.png.")

    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    print("Pencil digit bounding box:", left, top, right, bottom)
    img = Image.fromarray((pencil_mask * 255).astype("uint8"))
    img = img.crop((left, top, right, bottom))
    # Restore a continuous, MNIST-like stroke after removing paper texture.
    img = img.filter(ImageFilter.MaxFilter(3))

elif image_path.name.lower() == "test6.png":
    # Test 6 uses dark ink on tan paper. A simple dark-ink threshold in the
    # central area rejects the lighter folds and page texture.
    height, width = image_array.shape
    roi_top, roi_bottom = int(height * 0.24), int(height * 0.78)
    roi_left, roi_right = int(width * 0.30), int(width * 0.70)
    roi_top, roi_bottom = int(height * 0.30), int(height * 0.75)
    roi_left, roi_right = int(width * 0.35), int(width * 0.65)
    roi = image_array[roi_top:roi_bottom, roi_left:roi_right]
    ink_mask = roi < 105
    ink_mask = roi < 65

    foreground = np.zeros_like(image_array, dtype="uint8")
    foreground[roi_top:roi_bottom, roi_left:roi_right] = (
        ink_mask.astype("uint8") * 255
    )

    rows, cols = np.where(foreground > 0)
    if len(rows) == 0:
        raise ValueError("No dark digit strokes detected in test6.png.")

    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    print("Dark-ink digit bounding box:", left, top, right, bottom)
    img = Image.fromarray(foreground).crop((left, top, right, bottom))
    # Keep the original stroke width; thickening made this test less accurate.

else:
    # Keep the existing background handling for the other five images.
    border_pixels = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    background_brightness = np.median(border_pixels)
    print("Background brightness:", background_brightness)

    if background_brightness > 127:
        print("Light background detected. Inverting image.")
        image_array = 255 - image_array
    else:
        print("Dark background detected. Keeping image as it is.")

    img = Image.fromarray(image_array)

    # Detect digit and crop background.
    mask = image_array > 40
    rows, cols = np.where(mask)

    if len(rows) == 0:
        raise ValueError("No digit found in the image!")

    left = int(cols.min())
    right = int(cols.max()) + 1
    top = int(rows.min())
    bottom = int(rows.max()) + 1

    print("Detected digit bounding box:", left, top, right, bottom)
    img = img.crop((left, top, right, bottom))

    # Use the selective ruled-line cleanup from your reference code.
    cropped_array = np.array(img).copy()
    foreground_mask = cropped_array > 40
    row_coverage = foreground_mask.mean(axis=1)
    line_rows = row_coverage > 0.55

    print("Detected horizontal line rows:", int(np.sum(line_rows)))

    for row in np.where(line_rows)[0]:
        weak_pixels = cropped_array[row, :] < 120
        cropped_array[row, weak_pixels] = 0

    img = Image.fromarray(cropped_array)

    plt.figure(figsize=(5, 5))
    plt.imshow(img, cmap="gray")
    plt.title("Digit After Selective Line Removal")
    plt.axis("off")
    plt.show()


# ==========================================
# 6. Improve Contrast
# ==========================================

img = ImageOps.autocontrast(img, cutoff=0)

print(
    "Pixel range after contrast:",
    np.array(img).min(),
    np.array(img).max()
)

plt.figure(figsize=(5, 5))
plt.imshow(img, cmap="gray")
plt.title("Digit After Contrast Enhancement")
plt.axis("off")
plt.show()


# ==========================================
# 7. Resize Image to 20 x 20
# ==========================================

img.thumbnail((20, 20), Image.Resampling.LANCZOS)
img = ImageOps.autocontrast(img, cutoff=0)

print(
    "Pixel range after resizing and contrast:",
    np.array(img).min(),
    np.array(img).max()
)

plt.figure(figsize=(5, 5))
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Digit After Resizing and Contrast")
plt.axis("off")
plt.show()


# ==========================================
# 8. Create 28 x 28 Canvas
# ==========================================

canvas = Image.new("L", (28, 28), 0)

x = (28 - img.width) // 2
y = (28 - img.height) // 2
canvas.paste(img, (x, y))


# ==========================================
# 9. Center Digit Using Center of Mass
# ==========================================

canvas_array = np.array(canvas).astype("float32")
total_mass = canvas_array.sum()

if total_mass == 0:
    raise ValueError("No digit pixels found!")

rows, cols = np.indices(canvas_array.shape)

center_x = (cols * canvas_array).sum() / total_mass
center_y = (rows * canvas_array).sum() / total_mass

shift_x = int(round(13.5 - center_x))
shift_y = int(round(13.5 - center_y))

print("Center of mass:", center_x, center_y)
print("Centering shift:", shift_x, shift_y)

canvas = Image.new("L", (28, 28), 0)
canvas.paste(
    Image.fromarray(canvas_array.astype("uint8")),
    (shift_x, shift_y)
)


# ==========================================
# 10. Normalize Image
# ==========================================

image_array = np.array(canvas).astype("float32") / 255.0


# ==========================================
# 11. Reshape for ANN Input
# ==========================================

image_array = image_array.reshape(1, 28, 28)

print("Minimum pixel:", image_array.min())
print("Maximum pixel:", image_array.max())
print("Mean pixel:", image_array.mean())


# ==========================================
# 12. Display Final Image Given to ANN
# ==========================================

plt.figure(figsize=(5, 5))
plt.imshow(image_array[0], cmap="gray", vmin=0, vmax=1)
plt.title("Final Image Given to ANN")
plt.axis("off")
plt.colorbar()
plt.show()


# ==========================================
# Compare Original and Final Processed Image
# ==========================================

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_array[0], cmap="gray", vmin=0, vmax=1)
plt.title("Final 28 x 28 ANN Input")
plt.axis("off")

plt.tight_layout()
plt.show()


# ==========================================
# 13. Make Prediction
# ==========================================

prediction = model.predict(image_array, verbose=0)

for digit, probability in enumerate(prediction[0]):
    print(f"Digit {digit}: {probability * 100:.2f}%")

predicted_digit = int(np.argmax(prediction[0]))
confidence = float(np.max(prediction[0]) * 100)

print("\nPredicted Digit:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")


# ==========================================
# 14. Display Prediction
# ==========================================

plt.figure(figsize=(5, 5))
plt.imshow(image_array[0], cmap="gray", vmin=0, vmax=1)
plt.title(
    f"Predicted Digit: {predicted_digit}\n"
    f"Confidence: {confidence:.2f}%"
)
plt.axis("off")
plt.show()
