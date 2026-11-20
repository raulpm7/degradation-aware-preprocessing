"""Preprocessing for noise degradations."""
import numpy as np
import cv2 

def gaussian_noise(images):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    raise NotImplementedError

def median_filter(images, ksize=3):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    filtered = []
    for img in images:
        filtered.append(cv2.medianBlur(img, ksize))

    return np.stack(filtered)

def _adaptive_median_channel(img, s_max):
    """img: (32, 32) uint8, one channel -> (32, 32) uint8"""
    p = s_max // 2
    padded = np.pad(img, p, mode="reflect")  # extra border so the window fits at the corners
    out = img.copy()

    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            g = img[y, x]
            for s in range(3, s_max + 1, 2):  # windows 3x3, 5x5, ..., s_max x s_max
                r = s // 2
                window = padded[y + p - r : y + p + r + 1, x + p - r : x + p + r + 1]
                zmin, zmed, zmax = window.min(), np.median(window), window.max()

                if zmin < zmed < zmax:         # Stage A: the median is reliable
                    if not (zmin < g < zmax):  # Stage B: g is an impulse
                        out[y, x] = zmed
                    break                      # decided, no need to grow the window
            # if no window gives a reliable median, out[y, x] stays as g
    return out

def _adaptive_median_image(img, s_max):
    """img: (32, 32, 3) uint8 -> (32, 32, 3) uint8, each channel filtered separately"""
    red = _adaptive_median_channel(img[:, :, 0], s_max)
    green = _adaptive_median_channel(img[:, :, 1], s_max)
    blue = _adaptive_median_channel(img[:, :, 2], s_max)

    return np.stack([red, green, blue], axis=2)

def impulse_noise(images, s_max=7):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    return np.stack([_adaptive_median_image(img, s_max) for img in images])
