from pathlib import Path

import numpy as np
import pandas as pd

from data import load_clean_test
from evaluate import accuracy
from models import load_model

C_DIR = Path("data/CIFAR-10-C")
RESULTS_DIR = Path("results")
CORRUPTIONS = [
    "gaussian_noise", "impulse_noise",   # Raúl
    "defocus_blur", "motion_blur",       # Mark
    "jpeg_compression", "pixelate",      # Jordan
    "brightness", "contrast",            
]

model = load_model()
rows = []

# Clean images (severity 0 = no degradation)
clean_images, clean_labels = load_clean_test()
acc = accuracy(model, clean_images, clean_labels)
rows.append({"corruption": "clean", "severity": 0, "method": "none", "accuracy": acc})
print(f"clean: {acc:.4f}")

# CIFAR-10-C, no preprocessing
labels_c = np.load(C_DIR / "labels.npy")
for name in CORRUPTIONS:
    data = np.load(C_DIR / f"{name}.npy", mmap_mode="r")
    for s in range(5):
        start = s * 10000
        end = start + 10000
        images = np.asarray(data[start:end])
        labels = labels_c[start:end]
        acc = accuracy(model, images, labels)
        rows.append({"corruption": name, "severity": s + 1, "method": "none", "accuracy": acc})
        print(f"{name} sev {s + 1}: {acc:.4f}")

# Save in long format
results = pd.DataFrame(rows)
RESULTS_DIR.mkdir(exist_ok=True)
results.to_csv(RESULTS_DIR / "baseline.csv", index=False)