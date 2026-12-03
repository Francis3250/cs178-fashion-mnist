"""
CS 178 Final Project - shared evaluation helpers.
Every model uses these functions so results, predictions and figures
all come out in the same format.

    from evaluate import save_results, plot_tuning_curve, plot_confusion

Model keys (use exactly these):  "knn", "lr", "centroid", "nn"
(extra models are fine, e.g. "tree" - just pick a short lowercase key)

Output folders (created automatically):
    results/results_<key>.json   numbers for the results table
    results/preds_<key>.npy      10000 test predictions, same order as y_test
    figures/tuning_<key>.png     hyperparameter tuning curve
    figures/cm_<key>.png         test confusion matrix
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
N_TEST = 10000


def _to_builtin(obj):
    """Make numpy values JSON-friendly."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_results(model_key, model_name,
                 hyperparams_searched, best_hyperparams,
                 y_train, train_pred,
                 y_val, val_pred,
                 y_test, test_pred,
                 train_time_sec=None, notes=""):
    """Save the final numbers + test predictions for one model.

    Call this ONCE, after you picked the best hyperparameters on the
    validation set and retrained on the training set (not train+val).

    model_key            short id, e.g. "lr"
    model_name           readable name, e.g. "Logistic Regression"
    hyperparams_searched dict, e.g. {"C": [0.001, 0.01, 0.1, 1, 10]}
    best_hyperparams     dict, e.g. {"C": 0.1}
    *_pred               predicted labels (ints 0-9) for each split
    train_time_sec       seconds to train the final model (optional)
    notes                anything extra, e.g. "StandardScaler fit on train"
    """
    test_pred = np.asarray(test_pred).astype(int)
    if test_pred.shape != (N_TEST,):
        raise ValueError(f"test_pred must have shape ({N_TEST},), got {test_pred.shape}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    y_test = np.asarray(y_test)
    per_class = [float(np.mean(test_pred[y_test == c] == c)) for c in range(10)]

    record = {
        "model_key": model_key,
        "model": model_name,
        "hyperparams_searched": hyperparams_searched,
        "best_hyperparams": best_hyperparams,
        "train_acc": round(float(accuracy_score(y_train, train_pred)), 4),
        "val_acc": round(float(accuracy_score(y_val, val_pred)), 4),
        "test_acc": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_per_class_acc": [round(p, 4) for p in per_class],
        "train_time_sec": None if train_time_sec is None else round(float(train_time_sec), 1),
        "notes": notes,
    }
    json_path = os.path.join(RESULTS_DIR, f"results_{model_key}.json")
    with open(json_path, "w") as f:
        json.dump(_to_builtin(record), f, indent=2)
    np.save(os.path.join(RESULTS_DIR, f"preds_{model_key}.npy"), test_pred)

    print(f"Saved {json_path} and preds_{model_key}.npy")
    print(f"  train {record['train_acc']:.4f} | val {record['val_acc']:.4f} | test {record['test_acc']:.4f}")
    return record


def plot_tuning_curve(model_key, param_name, values, train_accs, val_accs,
                      log_x=False, title=None):
    """Plot train + validation accuracy against one hyperparameter.

    values      the hyperparameter values you tried, e.g. [0.001, 0.01, 0.1, 1, 10]
    train_accs  training accuracy for each value
    val_accs    validation accuracy for each value
    log_x       True for values spread over orders of magnitude (like C)
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    numeric = all(isinstance(v, (int, float, np.number)) for v in values)
    x = values if numeric else range(len(values))
    ax.plot(x, train_accs, "o-", label="train")
    ax.plot(x, val_accs, "s-", label="validation")
    if not numeric:
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(v) for v in values])
    if log_x and numeric:
        ax.set_xscale("log")
    best = int(np.argmax(val_accs))
    ax.axvline(x[best] if numeric else best, color="gray", ls="--", lw=1)
    ax.set_xlabel(param_name)
    ax.set_ylabel("accuracy")
    ax.set_title(title or f"{model_key}: tuning {param_name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, f"tuning_{model_key}.png")
    fig.savefig(path, dpi=200)
    print("Saved", path, f"(best {param_name} = {values[best]})")
    return fig


def plot_confusion(model_key, y_test, test_pred, class_names, title=None):
    """Plot the test-set confusion matrix with class names, rows = true label."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, test_pred, labels=range(10))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_title(title or f"{model_key}: test confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, f"cm_{model_key}.png")
    fig.savefig(path, dpi=200)
    print("Saved", path)
    return fig
