from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

baseline = pd.read_csv("results/baseline.csv")
blur = pd.read_csv("results/blur.csv")
adaptive = pd.read_csv("results/blur_adaptive.csv")

adaptive = adaptive[adaptive["corruption"] == "defocus_blur"]

results = pd.concat([baseline, blur, adaptive], ignore_index=True)

Path("results").mkdir(exist_ok=True)

for corruption in ["defocus_blur", "motion_blur"]:

    data = results[results["corruption"] == corruption]

    plt.figure(figsize=(8, 5))

    for method in data["method"].unique():
        values = data[data["method"] == method]
        values = values.sort_values("severity")

        plt.plot(
            values["severity"],
            values["accuracy"] * 100,
            marker="o",
            label=method
        )

    plt.xlabel("Blur Severity")
    plt.ylabel("Classification Accuracy (%)")
    plt.title(corruption.replace("_", " ").title())
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"results/{corruption}_accuracy.png",
        dpi=300
    )

    plt.close()

print("Graphs saved successfully.")