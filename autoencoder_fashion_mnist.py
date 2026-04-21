# final lab practical-
    # kaggle link-https://www.kaggle.com/code/harshitagadwe/notebook62d0926536


"""
Autoencoder on Fashion MNIST Dataset
-----------------------------------
Goal:
Reconstruct grayscale images using Autoencoder

Dataset:
Fashion MNIST (28x28 grayscale images of clothing items)

Steps:
1. Import libraries
2. Load dataset
3. Preprocess data
4. Build autoencoder
5. Train model
6. Reconstruct images
7. Evaluate performance (MSE, PSNR)
8. Visualize results
"""

# =========================
# 1. Import Libraries
# =========================
import numpy as np
import matplotlib.pyplot as plt
import math

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Reshape


# =========================
# 2. Load Dataset
# =========================
# Fashion MNIST contains 70,000 grayscale images (28x28)
(x_train, _), (x_test, _) = fashion_mnist.load_data()

print("Training data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)


# =========================
# 3. Preprocess Data
# =========================

# Normalize pixel values (0-255 → 0-1)
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.

# Reshape to add channel dimension (needed for neural networks)
# New shape: (samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("Reshaped training data:", x_train.shape)


# =========================
# 4. Build Autoencoder Model
# =========================

# Input layer
input_img = Input(shape=(28, 28, 1))

# -------- Encoder --------
# Convert 2D image → 1D vector
x = Flatten()(input_img)

# Reduce dimensions (compression)
x = Dense(128, activation='relu')(x)
encoded = Dense(32, activation='relu')(x)   # Bottleneck layer

# -------- Decoder --------
# Reconstruct image from compressed form
x = Dense(128, activation='relu')(encoded)
x = Dense(28 * 28, activation='sigmoid')(x)

# Convert back to 2D image
decoded = Reshape((28, 28, 1))(x)

# Create model
autoencoder = Model(input_img, decoded)

# Compile model
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# Show model summary
autoencoder.summary()


# =========================
# 5. Train Model
# =========================
history = autoencoder.fit(
    x_train, x_train,              # input = output
    epochs=5,                     # increase for better results
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)


# =========================
# 6. Reconstruct Images
# =========================
decoded_imgs = autoencoder.predict(x_test)


# =========================
# 7. Evaluate Performance
# =========================

# ---- MSE ----
mse = np.mean((x_test - decoded_imgs) ** 2)
print("\nMean Squared Error (MSE):", mse)

# ---- PSNR ----
if mse == 0:
    psnr = 100
else:
    psnr = 20 * math.log10(1.0 / math.sqrt(mse))

print("PSNR:", psnr)


# =========================
# 8. Visualization
# =========================

n = 5  # number of images to display
plt.figure(figsize=(12, 4))

for i in range(n):
    # Original images
    plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    plt.axis('off')

    # Reconstructed images
    plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')

plt.show()
