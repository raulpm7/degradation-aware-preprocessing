"""Detection features for noise degradations."""
import numpy as np


def gaussian_noise(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError


def impulse_noise(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError