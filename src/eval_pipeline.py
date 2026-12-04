from pathlib import Path
import numpy as np
import pandas as pd
import sys

from data import load_clean_test
from models import load_model
from evaluate import accuracy
from classifier import predict, split_idx, CORRUPTIONS
from pipeline import preprocess_images

C_DIR = Path("data/CIFAR-10-C")
RESULTS_DIR = Path("results")

model = load_model()
_, test_idx = split_idx()

# Optional smaller sample for testing
if len(sys.argv) > 1:
    test_idx = test_idx[:int(sys.argv[1])]

rows = []


def evaluate_condition(images, labels, name, severity):

    # Baseline
    baseline_acc = accuracy(model, images, labels)

    # Oracle: true corruption labels
    true_labels = np.full(len(images), name)
    oracle_images = preprocess_images(images, true_labels)
    oracle_acc = accuracy(model, oracle_images, labels)

    # Adaptive: predicted corruption labels
    predictions = predict(images)
    adaptive_images = preprocess_images(images, predictions)
    adaptive_acc = accuracy(model, adaptive_images, labels)

    for method, acc in [
        ("baseline", baseline_acc),
        ("oracle", oracle_acc),
        ("adaptive", adaptive_acc)
    ]:
        rows.append({
            "corruption": name,
            "severity": severity,
            "method": method,
            "accuracy": acc
        })

    print(f"{name} severity {severity}")
    print(f"Baseline: {baseline_acc:.4f}")
    print(f"Oracle: {oracle_acc:.4f}")
    print(f"Adaptive: {adaptive_acc:.4f}")
    print(flush=True)


# Clean images
clean_images, clean_labels = load_clean_test()

evaluate_condition(
    clean_images[test_idx],
    clean_labels[test_idx],
    "clean",
    0
)

# Corrupted images
labels_c = np.load(C_DIR / "labels.npy")

for name in CORRUPTIONS:

    data = np.load(
        C_DIR / f"{name}.npy",
        mmap_mode="r"
    )

    for s in range(5):

        indices = s * 10000 + test_idx

        images = np.asarray(data[indices])
        labels = labels_c[indices]

        evaluate_condition(
            images,
            labels,
            name,
            s + 1
        )

# Save results
RESULTS_DIR.mkdir(exist_ok=True)

if len(sys.argv) > 1:
    filename = "pipeline_test.csv"
else:
    filename = "pipeline.csv"

pd.DataFrame(rows).to_csv(
    RESULTS_DIR / filename,
    index=False
)

print(f"Results saved to results/{filename}")