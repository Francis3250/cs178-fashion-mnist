"""
CS 178 Final Project - shared Fashion-MNIST data split
Run once (e.g. in Jupyter:  %run make_split.py ), then send
fashion_mnist_split.npz to the whole team.

Split:
  - official test set (10k)          -> X_test,  y_test   (only for final evaluation!)
  - official train set (60k) split:
      80% -> X_train, y_train (48k)
      20% -> X_val,   y_val   (12k)
    stratified, random_state=42
Pixels are stored as uint8 (0-255), flattened to 784. Divide by 255 after loading.
"""
import gzip
import os
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

BASE_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
DATA_DIR = "fashion_raw"
OUT_FILE = "fashion_mnist_split.npz"
SEED = 42

CLASS_NAMES = np.array([
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
])


def download():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in FILES.values():
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(BASE_URL + name, path)


def load_images(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 784)          # flatten 28x28 -> 784


def load_labels(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def main():
    download()
    X_full = load_images(FILES["train_images"])
    y_full = load_labels(FILES["train_labels"])
    X_test = load_images(FILES["test_images"])
    y_test = load_labels(FILES["test_labels"])

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.2, random_state=SEED, stratify=y_full
    )

    np.savez_compressed(
        OUT_FILE,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        class_names=CLASS_NAMES,
    )

    # sanity checks - share this printout with the team
    print("Saved", OUT_FILE)
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        print(f"{name:5s}: X {X.shape}, y {y.shape}, per-class counts {np.bincount(y, minlength=10).tolist()}")
    print("Checksum (everyone should get the same):",
          int(X_train[:100].sum()), int(y_val.sum()))


if __name__ == "__main__":
    main()
