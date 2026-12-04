# ==========================================
# 1. Import Libraries
# ==========================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow.keras.datasets import mnist


# ==========================================
# 2. Project Paths and Reproducibility
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ANN_MODEL_PATH = BASE_DIR / "mnist_ann_model.keras"
CNN_MODEL_PATH = MODEL_DIR / "mnist_cnn_model.keras"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(42)


# ==========================================
# 3. Load the MNIST Dataset
# ==========================================

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Training images:", X_train.shape)
print("Test images:", X_test.shape)


# ==========================================
# 4. Normalize and Prepare Image Channels
# ==========================================

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# CNNs expect a channel dimension: height x width x channels.
X_train_cnn = X_train[..., np.newaxis]
X_test_cnn = X_test[..., np.newaxis]

print("CNN training input:", X_train_cnn.shape)
print("CNN test input:", X_test_cnn.shape)


# ==========================================
# 5. Build the Convolutional Neural Network
# ==========================================

cnn_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.30),
    tf.keras.layers.Dense(10, activation="softmax")
])

cnn_model.summary()


# ==========================================
# 6. Compile and Train the CNN
# ==========================================

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = cnn_model.fit(
    X_train_cnn,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.10,
    callbacks=[early_stopping],
    verbose=1
)


# ==========================================
# 7. Evaluate and Save the CNN
# ==========================================

cnn_test_loss, cnn_test_accuracy = cnn_model.evaluate(
    X_test_cnn,
    y_test,
    verbose=0
)

cnn_model.save(CNN_MODEL_PATH)

print("\nCNN evaluation")
print(f"Test loss: {cnn_test_loss:.4f}")
print(f"Test accuracy: {cnn_test_accuracy * 100:.2f}%")
print("CNN saved to:", CNN_MODEL_PATH)


# ==========================================
# 8. Evaluate the Existing ANN on the Same Test Set
# ==========================================

if not ANN_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ANN model not found: {ANN_MODEL_PATH}\n"
        "Run ann_model.py first so both models can be compared."
    )

ann_model = tf.keras.models.load_model(ANN_MODEL_PATH)

ann_test_loss, ann_test_accuracy = ann_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nANN vs CNN on the same MNIST test set")
print(f"ANN — loss: {ann_test_loss:.4f}, accuracy: {ann_test_accuracy * 100:.2f}%")
print(f"CNN — loss: {cnn_test_loss:.4f}, accuracy: {cnn_test_accuracy * 100:.2f}%")


# ==========================================
# 9. Review CNN Results by Digit
# ==========================================

cnn_probabilities = cnn_model.predict(X_test_cnn, verbose=0)
cnn_predictions = np.argmax(cnn_probabilities, axis=1)

print("\nCNN classification report")
print(classification_report(y_test, cnn_predictions, digits=4))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    cnn_predictions,
    display_labels=np.arange(10),
    cmap="Blues",
    colorbar=False
)
plt.title("CNN Confusion Matrix — MNIST Test Set")
plt.tight_layout()
plt.show()


# ==========================================
# 10. Plot Training and Validation Accuracy
# ==========================================

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training Progress")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

