"""Detection features for block-artifact degradations."""
import numpy as np


def jpeg_compression(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError


def pixelate(images):
    """images: (N, 32, 32, 3) uint8 -> (N,) float score"""
    raise NotImplementedError