"""
CS 178 Final Project - combine everyone's results (for Section 5).
Put all results/results_*.json and results/preds_*.npy into results/, then:

    %run combine_results.py

Outputs:
    results/results_table.csv        one row per model
    figures/accuracy_bar.png         train / val / test accuracy per model
    figures/per_class_acc.png        test accuracy per class, per model
    figures/error_overlap.png        "of model A's errors, what fraction does model B also get wrong?"
    results/error_overlap.csv        same numbers as a table
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from load_data import load_data

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
ORDER = ["centroid", "knn", "lr", "nn"]   # display order; other keys go at the end


def load_all():
    records = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "results_*.json")):
        with open(path) as f:
            r = json.load(f)
        records[r["model_key"]] = r
    keys = [k for k in ORDER if k in records] + sorted(k for k in records if k not in ORDER)
    return [records[k] for k in keys]


def results_table(records):
    lines = ["model,best_hyperparams,train_acc,val_acc,test_acc,train_time_sec"]
    for r in records:
        hp = "; ".join(f"{k}={v}" for k, v in r["best_hyperparams"].items())
        lines.append(f'{r["model"]},"{hp}",{r["train_acc"]},{r["val_acc"]},{r["test_acc"]},{r["train_time_sec"]}')
    path = os.path.join(RESULTS_DIR, "results_table.csv")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved", path)
    print()
    print(f'{"model":28s} {"train":>7s} {"val":>7s} {"test":>7s}')
    for r in records:
        print(f'{r["model"]:28s} {r["train_acc"]:7.4f} {r["val_acc"]:7.4f} {r["test_acc"]:7.4f}')
    print()


def accuracy_bar(records):
    names = [r["model"] for r in records]
    x = np.arange(len(records))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, split in enumerate(["train_acc", "val_acc", "test_acc"]):
        vals = [r[split] for r in records]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=split.replace("_acc", ""))
        if split == "test_acc":
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("accuracy")
    low = min(min(r["train_acc"], r["val_acc"], r["test_acc"]) for r in records)
    ax.set_ylim(max(0, low - 0.1), 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "accuracy_bar.png")
    fig.savefig(path, dpi=200)
    print("Saved", path)


def per_class_plot(records, class_names):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(10)
    w = 0.8 / len(records)
    for i, r in enumerate(records):
        ax.bar(x + (i - (len(records) - 1) / 2) * w, r["test_per_class_acc"], w, label=r["model"])
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8, ncol=len(records), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "per_class_acc.png")
    fig.savefig(path, dpi=200)
    print("Saved", path)


def error_overlap(records, y_test):
    keys = [r["model_key"] for r in records]
    names = [r["model"] for r in records]
    wrong = {k: np.load(os.path.join(RESULTS_DIR, f"preds_{k}.npy")) != y_test for k in keys}
    n = len(keys)
    M = np.zeros((n, n))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            M[i, j] = (wrong[a] & wrong[b]).sum() / max(wrong[a].sum(), 1)

    lines = ["errors_of \\ also_wrong_in," + ",".join(names)]
    for i in range(n):
        lines.append(names[i] + "," + ",".join(f"{v:.3f}" for v in M[i]))
    with open(os.path.join(RESULTS_DIR, "error_overlap.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(M, cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("also wrong in model B")
    ax.set_ylabel("errors of model A")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Error overlap (row A, column B)")
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "error_overlap.png")
    fig.savefig(path, dpi=200)
    print("Saved", path, "and results/error_overlap.csv")
    all_wrong = np.logical_and.reduce([wrong[k] for k in keys])
    print(f"Test images that ALL models get wrong: {all_wrong.sum()}")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    records = load_all()
    if not records:
        print("No results/results_*.json found yet.")
        return
    *_, y_test, class_names = load_data()
    results_table(records)
    accuracy_bar(records)
    per_class_plot(records, class_names)
    error_overlap(records, y_test)


if __name__ == "__main__":
    main()
