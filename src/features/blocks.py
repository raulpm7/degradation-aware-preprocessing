# Detection features for block-artifact degradations in CIFAR-10-C.
# jpeg_compression: fraction of high-frequency 8x8 DCT coefficients that are ~0 (JPEG zeroes them).
# pixelate: fraction of neighboring pixels that are almost identical (pixelation copies values).
import cv2
import numpy as np

_u, _v = np.meshgrid(range(8), range(8), indexing="ij")
_HIGH = (_u + _v) >= 6


def jpeg_compression(images, thr=0.5):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    scores = np.empty(len(images))
    for k, img in enumerate(images):
        y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) - 128
        coeffs = [cv2.dct(y[i:i + 8, j:j + 8])[_HIGH] for i in range(0, 32, 8) for j in range(0, 32, 8)]
        scores[k] = (np.abs(np.concatenate(coeffs)) < thr).mean()
    return scores


def pixelate(images, tol=1.0):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    g = images.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dx = np.abs(np.diff(g, axis=2)) <= tol
    dy = np.abs(np.diff(g, axis=1)) <= tol
    return (dx.mean(axis=(1, 2)) + dy.mean(axis=(1, 2))) / 2
