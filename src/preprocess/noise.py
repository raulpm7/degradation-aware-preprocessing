"""Preprocessing for noise degradations."""
import numpy as np
import cv2 
from scipy.ndimage import uniform_filter

def mean_filter(images, size=3):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8
    Arithmetic mean filter on each channel (size x size window, no mixing across channels)."""
    out = uniform_filter(images.astype(np.float32), size=(1, size, size, 1))
    return np.clip(out, 0, 255).astype(np.uint8)

def _estimate_sigma(img, block=4, pct=10, sat_margin=10):
    """img: (32, 32, 3) uint8 -> estimated gaussian noise std.
    Noise is measured in the flattest 4x4 blocks (all channels pooled), where the
    image itself barely varies (G&W ch. 5, estimation of noise srtatistics)."""
    variances = []
    for ch in range(3):
        c = img[:, :, ch].astype(np.float32)
        n = c.shape[0] // block
        blocks = c.reshape(n, block, n, block).transpose(0, 2, 1, 3).reshape(-1, block * block)
        means = blocks.mean(axis=1)
        variances.append(blocks[(means > sat_margin) & (means < 255 - sat_margin) ].var(axis=1, ddof=1))
    variances = np.concatenate(variances)
    if variances.size == 0:  # fully saturated image
        return 0.0
    return float(np.sqrt(np.percentile(variances, pct)))

def _adaptive_local_channel(g, noise_var, size):
    """g: (32, 32) one channel -> (32, 32) float32
    Adaptive local noise reduction filter (G&W ch. 5): f = g - (noise_var / local_var) * (g - local_mean)"""
    g = g.astype(np.float32)
    local_mean = uniform_filter(g, size)
    local_var = np.maximum(uniform_filter(g * g, size) - local_mean**2, 0)  # >= 0 despite rounding errors
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(local_var != 0, np.minimum(noise_var / local_var, 1), 1)  # ratio clipped to 1
    return g - ratio * (g - local_mean)

def _adaptive_local_image(img, size):
    """img: (32, 32, 3) uint8 -> (32, 32, 3) uint8, same noise variance for the three channels"""
    noise_var = _estimate_sigma(img) ** 2
    channels = [_adaptive_local_channel(img[:, :, ch], noise_var, size) for ch in range(3)]
    return np.clip(np.stack(channels, axis=2), 0, 255).astype(np.uint8)

def gaussian_noise(images, size=3):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    return np.stack([_adaptive_local_image(img, size) for img in images])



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

