# Preprocessing for block-artifact degradations in CIFAR-10-C.
# jpeg_compression: smooths JPEG block edges with a bilateral filter.
# pixelate: softens pixel blocks, picking the strength from how pixelated each image is.
import cv2
import numpy as np


def _pixelate_score(images, tol=1.0):
    g = images.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dx = np.abs(np.diff(g, axis=2)) <= tol
    dy = np.abs(np.diff(g, axis=1)) <= tol
    return (dx.mean(axis=(1, 2)) + dy.mean(axis=(1, 2))) / 2


def jpeg_compression(images, sigma_color=30, sigma_space=2):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    return np.stack([cv2.bilateralFilter(img, 5, sigma_color, sigma_space) for img in images])


def pixelate(images, t_low=0.30, t_high=0.40):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    scores = _pixelate_score(images)
    out = np.empty_like(images)
    for k, (img, s) in enumerate(zip(images, scores)):
        if s < t_low:
            out[k] = cv2.GaussianBlur(img, (0, 0), 0.5)
        elif s < t_high:
            out[k] = cv2.GaussianBlur(img, (0, 0), 0.6)
        else:
            small = cv2.resize(img, (27, 27), interpolation=cv2.INTER_AREA)
            out[k] = cv2.resize(small, (32, 32), interpolation=cv2.INTER_CUBIC)
    return out
