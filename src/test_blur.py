import numpy as np
import pandas as pd

from preprocess.blur import defocus_blur, motion_blur
from evaluate import accuracy
from models import load_model

model = load_model()
labels = np.load("data/CIFAR-10-C/labels.npy")

baseline = pd.read_csv("results/baseline.csv")

methods = {
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur
}

for name, function in methods.items():

    data = np.load(
        f"data/CIFAR-10-C/{name}.npy",
        mmap_mode="r"
    )

    for s in range(5):
        start = s * 10000
        end = start + 10000

        images = np.asarray(data[start:end])
        processed = function(images)

        assert processed.shape == images.shape
        assert processed.dtype == np.uint8

        acc = accuracy(model, processed, labels[start:end])

        original = baseline[
            (baseline["corruption"] == name)
            & (baseline["severity"] == s + 1)
            & (baseline["method"] == "none")
        ]["accuracy"].iloc[0]

        print(f"{name} severity {s + 1}")
        print(f"Baseline: {original:.4f}")
        print(f"Preprocessed: {acc:.4f}")
        print(f"Improvement: {(acc - original)*100:.2f} pp")
        print(flush=True)