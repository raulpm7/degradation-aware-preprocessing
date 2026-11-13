"""Preprocessing for block-artifact degradations (JPEG compression and pixelate)."""
import cv2
import numpy as np



def jpeg_compression(images, sigma_color=30, sigma_space=2):
    """Smooth out JPEG block edges with an edge-preserving bilateral filter.

    images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8
    """
    return np.stack([cv2.bilateralFilter(img, 5, sigma_color, sigma_space) for img in images])


def pixelate(images):
    """images: (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8"""
    raise NotImplementedError
