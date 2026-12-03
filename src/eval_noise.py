"""Evaluates the noise preprocessing on CIFAR-10-C with the pretrained ResNet-20.
For clean images and each severity of impulse and gaussian noise, it measures accuracy
with no preprocessing and with each filter (median / adaptive median for impulse,
mean / adaptive local noise reduction for gaussian).
Run from the repo root: python src/eval_noise.py
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from data import load_clean_test
from evaluate import accuracy
from models import load_model
from preprocess import noise

C_DIR = Path("data/CIFAR-10-C")
RESULTS_DIR = Path("results")


def evaluate_impulse(model, images, labels, corruption, severity):
    """Returns one row per method with its accuracy on the given images."""
    median_once = noise.median_filter(images)
    median_twice = noise.median_filter(median_once)
    adaptive = noise.impulse_noise(images)

    rows = []
    rows.append({"corruption": corruption, "severity": severity, "method": "none",
                 "accuracy": accuracy(model, images, labels)})
    rows.append({"corruption": corruption, "severity": severity, "method": "median_3x3",
                 "accuracy": accuracy(model, median_once, labels)})
    rows.append({"corruption": corruption, "severity": severity, "method": "median_3x3_x2",
                 "accuracy": accuracy(model, median_twice, labels)})
    rows.append({"corruption": corruption, "severity": severity, "method": "adaptive_median",
                 "accuracy": accuracy(model, adaptive, labels)})
    return rows

def evaluate_gaussian(model, images, labels, corruption, severity):
    """Returns one row per method with its accuracy on the given images."""
    mean_3x3 = noise.mean_filter(images)
    adaptive_local = noise.gaussian_noise(images)

    rows = []
    rows.append({"corruption": corruption, "severity": severity, "method": "none",
                 "accuracy": accuracy(model, images, labels)})
    rows.append({"corruption": corruption, "severity": severity, "method": "mean_3x3",
                 "accuracy": accuracy(model, mean_3x3, labels)})
    rows.append({"corruption": corruption, "severity": severity, "method": "adaptive_local",
                 "accuracy": accuracy(model, adaptive_local, labels)})
    return rows

model = load_model()
rows = []

# Clean images: how much does each filter hurt images with no noise?
start = time.time()
clean_images, clean_labels = load_clean_test()
rows += evaluate_impulse(model, clean_images, clean_labels, "impulse_noise", 0)
rows += evaluate_gaussian(model, clean_images, clean_labels, "gaussian_noise", 0)
print(f"clean done ({time.time() - start:.0f} s)")

# Impulse noise, severities 1-5
labels_c = np.load(C_DIR / "labels.npy")
data = np.load(C_DIR / "impulse_noise.npy", mmap_mode="r")
for s in range(5):
    start = time.time()
    images = np.asarray(data[s * 10000 : (s + 1) * 10000])
    labels = labels_c[s * 10000 : (s + 1) * 10000]
    rows += evaluate_impulse(model, images, labels, "impulse_noise", s + 1)
    print(f"impulse_noise sev {s + 1} done ({time.time() - start:.0f} s)")

# Gaussian noise, severities 1-5
data = np.load(C_DIR / "gaussian_noise.npy", mmap_mode="r")
for s in range(5):
    start = time.time()
    images = np.asarray(data[s * 10000 : (s + 1) * 10000])
    labels = labels_c[s * 10000 : (s + 1) * 10000]
    rows += evaluate_gaussian(model, images, labels, "gaussian_noise", s + 1)
    print(f"gaussian_noise sev {s + 1} done ({time.time() - start:.0f} s)")

# Save
results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "noise.csv", index=False)
print(results)