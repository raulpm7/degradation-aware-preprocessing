from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

DATA_DIR = Path("data")


def load_clean_test():
    """Return the clean CIFAR-10 test set as (images, labels)."""
    dataset = CIFAR10(root=DATA_DIR, train=False, download=True)
    images = dataset.data
    labels = np.array(dataset.targets)
    return images, labels


if __name__ == "__main__":
    images, labels = load_clean_test()
    print(images.shape, images.dtype)
    print(labels.shape, labels[:10])
    print(CIFAR10(root=DATA_DIR, train=False).classes)