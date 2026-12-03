# Detection features for noise degradations in CIFAR-10-C.
# impulse_noise: fraction of values at 0 or 255 that differ by more than min_jump from their 3x3 median (isolated extremes, not saturated regions).
import numpy as np
import cv2
from preprocess.noise import estimate_sigma


def gaussian_noise(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score
    Estimated noise std from the flattest 4x4 blocks (same estimator as the filter)."""
    scores = np.empty(len(images))
    for k, img in enumerate(images):
        scores[k] = estimate_sigma(img)
    return scores


def impulse_noise(images, min_jump=50):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    scores = np.empty(len(images))
    for k, img in enumerate(images):
        extreme = np.isin(img, [0, 255])                                 # value is 0 or 255
        median = cv2.medianBlur(img, 3)
        jump = np.abs(img.astype(int) - median.astype(int)) > min_jump  # far from its 3x3 neighborhood
        scores[k] = (extreme & jump).mean()                              # isolated extreme values
    return scores