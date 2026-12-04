import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

'''print("First image label:", y_train[0])
print("First image pixel values:")
print(X_train[0])

print("First image shape:", X_train[0].shape)
print("Minimum pixel value:", X_train[0].min())
print("Maximum pixel value:", X_train[0].max())

# Display the first training image
plt.imshow(X_train[0], cmap='gray')

# Display its actual label
plt.title(f"Actual Digit: {y_train[0]}")

# Remove axis numbers
plt.axis('off')

# Show the image
plt.show()
'''
'''
plt.figure(figsize=(12, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(X_train[i], cmap='gray')

    plt.title(f"Label: {y_train[i]}")

    plt.axis('off')

plt.tight_layout()
plt.show()



X_train = X_train / 255.0
X_test = X_test / 255.0

print("Minimum:", X_train.min())
print("Maximum:", X_train.max())

'''