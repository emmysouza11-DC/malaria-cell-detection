"""Preprocessing used to train the final model (Model 2).

Mirrors the notebook pipeline exactly:
RGB -> resize to 64x64 -> scale to [0, 1] -> convert to HSV (hue scaled to [0, 1])
-> 5x5 Gaussian blur.
"""
import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 64
CLASS_NAMES = ("Uninfected", "Parasitized")  # label 0, label 1


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Return a (64, 64, 3) float32 array ready for the model."""
    rgb = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)  # float input -> H in [0, 360]
    hsv[..., 0] /= 360.0
    return cv2.GaussianBlur(hsv, (5, 5), 0)


def preprocess_batch(images) -> np.ndarray:
    """Stack several PIL images into a (n, 64, 64, 3) batch."""
    return np.stack([preprocess_image(img) for img in images])
