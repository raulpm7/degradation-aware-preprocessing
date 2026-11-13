# Evaluates the JPEG code on CIFAR-10-C with the pretrained ResNet-20.
# For each severity it prints accuracy before and after preprocessing and the average feature score.
# Run from the repo root: python src/eval_blocks.py
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data import load_clean_test
from models import load_model
from preprocess import blocks as pre
from features import blocks as feat

C_DIR = Path("data/CIFAR-10-C")
N_PER_SEVERITY = 2000
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


@torch.no_grad()
def accuracy(model, images, labels, batch=500):
    correct = 0
    for i in range(0, len(images), batch):
        x = (images[i:i + batch].astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2)
        correct += (model(x).argmax(1).numpy() == labels[i:i + batch]).sum()
    return correct / len(images)


def main():
    model = load_model()
    clean, clean_labels = load_clean_test()
    clean, clean_labels = clean[:N_PER_SEVERITY], clean_labels[:N_PER_SEVERITY]
    labels_c = np.load(C_DIR / "labels.npy")

    print(f"Clean accuracy: {accuracy(model, clean, clean_labels):.3f}")
    print(f"Clean feature: jpeg={feat.jpeg_compression(clean).mean():.3f}\n")

    for name in ["jpeg_compression"]:
        data = np.load(C_DIR / f"{name}.npy", mmap_mode="r")
        fix = getattr(pre, name)
        print(name)
        print("sev  acc_raw  acc_fixed  feat_jpeg")
        for s in range(5):
            idx = slice(s * 10000, s * 10000 + N_PER_SEVERITY)
            x, y = np.asarray(data[idx]), labels_c[idx]
            print(f"{s + 1:>3}  {accuracy(model, x, y):7.3f}  {accuracy(model, fix(x), y):9.3f}"
                  f"  {feat.jpeg_compression(x).mean():9.3f}")
        print()


if __name__ == "__main__":
    main()
