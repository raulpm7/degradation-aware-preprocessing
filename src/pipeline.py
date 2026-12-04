import numpy as np

from preprocess.noise import gaussian_noise, impulse_noise
from preprocess.blur import defocus_blur, motion_blur
from preprocess.blocks import jpeg_compression, pixelate


METHODS = {
    "gaussian_noise": gaussian_noise,
    "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur,
    "jpeg_compression": jpeg_compression,
    "pixelate": pixelate
}


def preprocess_images(images, predictions):
    predictions = np.asarray(predictions)

    if predictions.shape != (len(images),):
        raise ValueError("Expected one prediction per image")

    processed = images.copy()

    for name in np.unique(predictions):

        if name == "clean":
            continue

        if name not in METHODS:
            raise ValueError(f"Unknown corruption: {name}")

        mask = predictions == name

        processed[mask] = METHODS[name](images[mask])

    return processed