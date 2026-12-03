"""
CS 178 Final Project - load the shared split.
Usage:
    from load_data import load_data
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_data()
Pixels are scaled to [0, 1]. Do NOT use X_test/y_test until final evaluation.
"""
import numpy as np


def load_data(path="fashion_mnist_split.npz"):
    d = np.load(path)
    X_train = d["X_train"] / 255.0
    X_val = d["X_val"] / 255.0
    X_test = d["X_test"] / 255.0
    return (X_train, d["y_train"], X_val, d["y_val"],
            X_test, d["y_test"], d["class_names"])
