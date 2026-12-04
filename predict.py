
# ==========================================
# 1. Import Required Libraries
# ==========================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from pathlib import Path


# ==========================================
# 2. Load the Saved Model
# ==========================================

model_path = Path(__file__).resolve().parent / "mnist_ann_model.keras"

model = tf.keras.models.load_model(model_path)

print("Model loaded successfully!")


# ==========================================
# 3. Load Test Dataset
# ==========================================

(_, _), (X_test, y_test) = mnist.load_data()


# ==========================================
# 4. Data Preprocessing
# ==========================================

X_test = X_test / 255.0


# ==========================================
# 5. Make Predictions
# ==========================================

predictions = model.predict(X_test[:100])


# ==========================================
# 6. Get Predicted Labels
# ==========================================

predicted_labels = np.argmax(predictions, axis=1)

print("\nPredicted Labels:", predicted_labels)

print("\nActual Labels:", y_test[:100])


# ==========================================
# 7. Visualize Predictions
# ==========================================

plt.figure(figsize=(12, 5))

for i in range(5):

    plt.subplot(1, 5, i + 1)

    plt.imshow(X_test[i], cmap='gray')

    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {predicted_labels[i]}"
    )

    plt.axis('off')

plt.tight_layout()
plt.show()
