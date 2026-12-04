"""Degradation classifier: detection features -> predicted degradation label.

Labels are the corruption names (e.g. "gaussian_noise", "defocus_blur") plus "clean",
so the pipeline can map each predicted label to its filter.

Run from the repo root to build the feature table and train the model:
    python src/classifier.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
import joblib

from data import load_clean_test
from features import noise as noise_feat
from features import blur as blur_feat
from features import blocks as blocks_feat

C_DIR = Path("data/CIFAR-10-C")
MODEL_PATH = Path("saved_models/classifier.joblib")

# Detection features 
FEATURES = {
    "impulse_noise": noise_feat.impulse_noise,
    "gaussian_noise": noise_feat.gaussian_noise,
    "defocus_blur": blur_feat.defocus_blur,
    "motion_blur": blur_feat.motion_blur,
    "jpeg_compression": blocks_feat.jpeg_compression,
    "pixelate": blocks_feat.pixelate,
}

# CIFAR-10-C blocks to load. Each one becomes a class label (plus "clean").
CORRUPTIONS = list(FEATURES)

def compute_features(images):
    """(N, 32, 32, 3) uint8 -> DataFrame with one score column per feature."""
    columns = {}
    for name, feature in FEATURES.items():
        columns[f"{name}_score"] = feature(images)   
    return pd.DataFrame(columns)

def corruption_table(corruption):
    """Feature table for one corruption: its 5 severities x 10000 images."""
    data = np.load(C_DIR / f"{corruption}.npy")    
    tables = []
    for s in range(1, 6):
        images = data[(s - 1) * 10000 : s * 10000]  
        df = compute_features(images)
        df["label"] = corruption
        df["severity"] = s
        df["idx"] = np.arange(len(images))
        tables.append(df)
    return pd.concat(tables, ignore_index=True)


def build_feature_table():
    """Clean images + every corruption, joined into one table."""
    clean, _ = load_clean_test()
    clean_df = compute_features(clean)
    clean_df["label"] = "clean"
    clean_df["severity"] = 0
    clean_df["idx"] = np.arange(len(clean))

    tables = [clean_df]
    for corruption in CORRUPTIONS:
        tables.append(corruption_table(corruption))
    return pd.concat(tables, ignore_index=True)

def split_idx():
    """Train/test split by photo: the same photo never ends up in both sets.
    CIFAR-10's test set is already in random order, so the first half works as a random split."""
    train_idx = np.arange(0, 5000)
    test_idx = np.arange(5000, 10000)
    return train_idx, test_idx

def train(table, train_idx):
    """Fits the random forest on the training photos only."""
    train_rows = table[table["idx"].isin(train_idx)]
    score_cols = [f"{name}_score" for name in FEATURES]

    X = train_rows[score_cols]
    y = train_rows["label"]

# Hyperparameters chosen with 3-fold GroupKFold CV on the training photos
# (see notebooks/classifier.ipynb): CV accuracy 0.845, test accuracy 0.849
    model = RandomForestClassifier(n_estimators=200, max_depth=20, max_features=2,
                               min_samples_leaf=1, class_weight="balanced",
                               n_jobs=-1, random_state=0)
    model.fit(X, y)
    return model

def predict(images):
    """(N, 32, 32, 3) uint8 -> (N,) array of predicted labels."""
    model = joblib.load(MODEL_PATH)
    X = compute_features(images)
    return model.predict(X)

if __name__ == "__main__":
    table = build_feature_table()
    train_idx, test_idx = split_idx()

    model = train(table, train_idx)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    test_rows = table[table["idx"].isin(test_idx)]
    score_cols = [f"{name}_score" for name in FEATURES]
    accuracy = (model.predict(test_rows[score_cols]) == test_rows["label"]).mean()
    print(f"Saved {MODEL_PATH} (test accuracy: {accuracy:.4f})")