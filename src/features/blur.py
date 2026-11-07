"""Detection features for blur degradations."""
import numpy as np


def defocus_blur(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError


def motion_blur(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError