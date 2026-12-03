"""Preprocessing for blur degradations."""
import cv2
import numpy as np

from features.blur import defocus_blur as blur_score


def laplacian_sharpening(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)

    return cv2.filter2D(image, -1, kernel)


def unsharp_masking(image):
    blurred = cv2.GaussianBlur(image, (3, 3), 1.0)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)


def defocus_blur(images):
    scores = blur_score(images)
    processed = np.empty_like(images)

    for i in range(len(images)):
        if scores[i] < 575:
            processed[i] = laplacian_sharpening(images[i])
        else:
            processed[i] = unsharp_masking(images[i])

    return processed


def motion_blur(images):
    processed = np.empty_like(images)

    for i in range(len(images)):
        processed[i] = unsharp_masking(images[i])

    return processed