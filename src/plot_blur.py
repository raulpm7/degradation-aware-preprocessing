from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

baseline = pd.read_csv("results/baseline.csv")
blur = pd.read_csv("results/blur.csv")

results = pd.concat([baseline, blur])

corruptions = ["defocus_blur", "motion_blur"]

methods = {
    "none": "Baseline",
    "laplacian": "Laplacian",
    "unsharp": "Unsharp Masking",
    "wiener": "Wiener Filter"
}

for corruption in corruptions:

    plt.figure(figsize=(8, 5))

    for method, label in methods.items():

        data = results[
            (results["corruption"] == corruption)
            & (results["method"] == method)
        ]

        data = data.sort_values("severity")

        plt.plot(
            data["severity"],
            data["accuracy"] * 100,
            marker="o",
            label=label
        )

    plt.title(
        corruption.replace("_", " ").title()
        + " Classification Accuracy"
    )

    plt.xlabel("Severity Level")
    plt.ylabel("Classification Accuracy (%)")
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        Path("results") / f"{corruption}_accuracy.png",
        dpi=300
    )

    plt.close()

print("Both blur graphs saved successfully.")