from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

results = Path("results")
df = pd.read_csv(results / "pipeline_test.csv")

corruptions = [
    "impulse_noise",
    "gaussian_noise",
    "defocus_blur",
    "motion_blur",
    "jpeg_compression",
    "pixelate"
]

methods = ["baseline", "oracle", "adaptive"]

# Accuracy vs severity for each corruption
for corruption in corruptions:

    subset = df[df["corruption"] == corruption]

    plt.figure(figsize=(8, 5))

    for method in methods:
        data = subset[subset["method"] == method]
        data = data.sort_values("severity")

        plt.plot(
            data["severity"],
            data["accuracy"] * 100,
            marker="o",
            label=method.capitalize()
        )

    plt.xlabel("Severity Level")
    plt.ylabel("Classification Accuracy (%)")
    plt.title(corruption.replace("_", " ").title())
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results / f"pipeline_{corruption}.png",
        dpi=300
    )

    plt.close()

# Average accuracy for each corruption
averages = df[df["corruption"] != "clean"]

averages = averages.groupby(
    ["corruption", "method"]
)["accuracy"].mean().unstack()

averages = averages.reindex(corruptions)

x = np.arange(len(corruptions))
width = 0.25

plt.figure(figsize=(12, 6))

for i, method in enumerate(methods):

    plt.bar(
        x + (i - 1) * width,
        averages[method] * 100,
        width,
        label=method.capitalize()
    )

plt.xticks(
    x,
    [name.replace("_", " ").title()
     for name in corruptions],
    rotation=15
)

plt.ylabel("Average Classification Accuracy (%)")
plt.title("Baseline vs Oracle vs Adaptive Preprocessing")
plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    results / "pipeline_comparison.png",
    dpi=300
)

plt.close()

# Overall average accuracy
overall = df[df["corruption"] != "clean"]
overall = overall.groupby("method")["accuracy"].mean()
overall = overall.reindex(methods) * 100

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Baseline", "Oracle", "Adaptive"],
    overall.values
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.ylabel("Average Classification Accuracy (%)")
plt.title("Overall Pipeline Performance")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    results / "pipeline_overall.png",
    dpi=300
)

plt.close()

print("All pipeline graphs saved.")

print("\nAverage accuracy by corruption:")
print((averages * 100).round(2))

print("\nOverall accuracy:")
print(overall.round(2))