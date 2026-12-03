from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate import accuracy
from models import load_model

C_DIR = Path("data/CIFAR-10-C")
RESULTS_DIR = Path("results")

CORRUPTIONS = ["defocus_blur", "motion_blur"]


def laplacian_sharpening(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)

    return cv2.filter2D(image, -1, kernel)


def unsharp_masking(image):
    blurred = cv2.GaussianBlur(image, (3, 3), 1.0)
    sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    return sharpened


def wiener_filter(image):
    img = image.astype(np.float32) / 255.0

    mean = cv2.blur(img, (3, 3))
    variance = cv2.blur(img ** 2, (3, 3)) - mean ** 2

    noise = np.mean(variance, axis=(0, 1), keepdims=True)

    restored = mean + (
        np.maximum(variance - noise, 0)
        / np.maximum(variance, 0.000001)
    ) * (img - mean)

    return np.clip(restored * 255, 0, 255).astype(np.uint8)


METHODS = {
    "laplacian": laplacian_sharpening,
    "unsharp": unsharp_masking,
    "wiener": wiener_filter
}

model = load_model()
labels_c = np.load(C_DIR / "labels.npy")
rows = []

for name in CORRUPTIONS:
    data = np.load(C_DIR / f"{name}.npy", mmap_mode="r")

    for s in range(5):
        start = s * 10000
        end = start + 10000

        images = np.asarray(data[start:end])
        labels = labels_c[start:end]

        for method, function in METHODS.items():

            processed = np.array([
                function(image) for image in images
            ])

            acc = accuracy(model, processed, labels)

            rows.append({
                "corruption": name,
                "severity": s + 1,
                "method": method,
                "accuracy": acc
            })

            print(
                f"{name} sev {s + 1} "
                f"{method}: {acc:.4f}",
                flush=True
            )

results = pd.DataFrame(rows)
RESULTS_DIR.mkdir(exist_ok=True)
results.to_csv(RESULTS_DIR / "blur.csv", index=False)