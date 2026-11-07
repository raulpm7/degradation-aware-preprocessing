"""Detection features for intensity degradations (optional)."""
import numpy as np


def brightness(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError


def contrast(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError