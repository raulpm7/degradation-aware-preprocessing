from pathlib import Path
import numpy as np

from data import load_clean_test
from classifier import predict, split_idx, CORRUPTIONS
from pipeline import preprocess_images

C_DIR = Path("data/CIFAR-10-C")
OUTPUT_DIR = Path("transformed_dataset")

OUTPUT_DIR.mkdir(exist_ok=True)

_, test_idx = split_idx()
test_idx = test_idx[:1000]

labels_c = np.load(C_DIR / "labels.npy")

# Process clean images
clean_images, clean_labels = load_clean_test()

images = clean_images[test_idx]
predictions = predict(images)
processed = preprocess_images(images, predictions)

np.savez_compressed(
    OUTPUT_DIR / "clean.npz",
    images=processed,
    labels=clean_labels[test_idx],
    predictions=predictions,
    indices=test_idx
)

print("Clean images saved.", flush=True)

# Process corrupted images
for name in CORRUPTIONS:

    data = np.load(
        C_DIR / f"{name}.npy",
        mmap_mode="r"
    )

    for s in range(5):

        indices = s * 10000 + test_idx

        images = np.asarray(data[indices])
        labels = labels_c[indices]

        predictions = predict(images)
        processed = preprocess_images(
            images, predictions
        )

        filename = f"{name}_severity_{s + 1}.npz"

        np.savez_compressed(
            OUTPUT_DIR / filename,
            images=processed,
            labels=labels,
            predictions=predictions,
            indices=indices
        )

        print(f"Saved {filename}", flush=True)

print("Transformed dataset export complete.")