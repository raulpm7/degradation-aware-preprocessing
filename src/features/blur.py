"""Detection features for blur degradations."""
import cv2
import numpy as np


def defocus_blur(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    scores = []

    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        scores.append(laplacian.var())

    return np.array(scores, dtype=np.float32)


def motion_blur(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    scores = []

    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)

        x_energy = np.mean(gx ** 2)
        y_energy = np.mean(gy ** 2)

        score = abs(x_energy - y_energy) / (
            x_energy + y_energy + 1e-8
        )

        scores.append(score)

    return np.array(scores, dtype=np.float32)