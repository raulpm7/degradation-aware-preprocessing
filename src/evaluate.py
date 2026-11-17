"""Shared evaluation: every accuracy in the project is measured with this function."""
import numpy as np
import torch

# CIFAR-10 normalization used to train the pretrained ResNet-20
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


@torch.no_grad()
def accuracy(model, images, labels, batch=500):
    """images: (N, 32, 32, 3) uint8, labels: (N,) -> accuracy in [0, 1]"""
    correct = 0
    for i in range(0, len(images), batch):
        x = (images[i:i + batch].astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2)
        correct += (model(x).argmax(1).numpy() == labels[i:i + batch]).sum()
    return correct / len(images)


if __name__ == "__main__":
    from data import load_clean_test
    from models import load_model

    model = load_model()
    images, labels = load_clean_test()
    print(f"Clean accuracy: {accuracy(model, images, labels):.4f}")