# Classical vs. Neural Classifiers on Fashion-MNIST

A controlled comparison of four classifiers — **nearest centroid, k-nearest neighbors, multinomial logistic regression and a multilayer perceptron** — on the [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) image dataset. Every model uses the same stratified train/validation split, the same hyperparameter-selection protocol and a single, held-out evaluation on the official test set, so the numbers are directly comparable.

Final project for **CS 178: Machine Learning & Data Mining** (UC Irvine, Fall 2026), built by a team of four.

## Results

| Model | Selected hyperparameter | Train | Validation | **Test** |
|---|---|---|---|---|
| Nearest Centroid | `shrink_threshold = 7` | 68.42% | 69.35% | **68.20%** |
| k-Nearest Neighbors | `k = 7` | 88.46% | 85.87% | **84.74%** |
| Logistic Regression | `C = 0.1` | 87.25% | 86.37% | **84.58%** |
| MLP (neural network) | `hidden_layer_sizes = (128,)` | 96.35% | 89.58% | **88.62%** |

![Train / validation / test accuracy per model](figures/accuracy_bar.png)

**Key findings**

- The **MLP is the most accurate model (88.6%)** but also has the largest train–test gap (7.7 points), i.e. it overfits the most. kNN and logistic regression land within 0.2 points of each other with smaller gaps; nearest centroid underfits.
- **Regularization matters for logistic regression**: validation accuracy peaks at `C = 0.1` and falls as regularization weakens, while training accuracy keeps rising (see [`figures/tuning_lr.png`](figures/tuning_lr.png)).
- **Shirt is the hardest class for every model** (14.7%–72.3% test accuracy). It is mostly confused with T-shirt/top, Pullover and Coat, while Trouser and Ankle boot are the easiest classes.
- **Errors are highly shared across models**: 62–72% of the MLP's mistakes are also made by each of the other models, and 507 test images are misclassified by all four.

| Per-class test accuracy | Error overlap between models |
|---|---|
| ![Per-class accuracy](figures/per_class_acc.png) | ![Error overlap](figures/error_overlap.png) |

## Method

**Data.** The official 60,000 training images are split once, stratified by class with `random_state=42`, into **48,000 train / 12,000 validation** images; the official **10,000-image test set** is held out. Images are flattened to 784 features and scaled to [0, 1]. The split is saved to one shared file (`fashion_mnist_split.npz`) so every model trains on identical data.

**Protocol (same for every model).**

```text
for each candidate hyperparameter value v:
    fit model(v) on train set
    record train and validation accuracy
v* = value with the highest validation accuracy
refit model(v*) on the train set only
evaluate once on the test set -> accuracy, per-class accuracy, confusion matrix
```

**Models and search spaces** (all scikit-learn):

| Model | Hyperparameter searched | Values |
|---|---|---|
| `NearestCentroid` | shrinkage threshold | None, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10 |
| `NearestNeighbors` (exact, Euclidean, majority vote) | k | 1, 3, 5, 7, 9, 11, 15, 21 |
| `LogisticRegression` (softmax, L2, lbfgs, max_iter=1000) | C (inverse regularization strength) | 0.001, 0.01, 0.1, 1, 10 |
| `MLPClassifier` (ReLU, Adam, α=1e-4, batch 128, ≤50 epochs) | hidden layers | (64,), (128,), (128, 64), (256, 128) |

Each run writes its results in a common format (`evaluate.py`): searched and selected hyperparameters, train/val/test accuracy, per-class accuracy, test predictions, a tuning curve and a confusion matrix. `combine_results.py` then merges all models into the comparison table and figures above.

## Repository structure

```text
├── fashion_mnist_split.npz   # shared stratified split (train / val / test)
├── make_split.py             # how the split was built (download + MD5-checked source files)
├── load_data.py              # load_data() -> X_train, y_train, X_val, y_val, X_test, y_test, class_names
├── evaluate.py               # save_results(), plot_tuning_curve(), plot_confusion()
├── combine_results.py        # merges all models into results_table.csv and comparison figures
├── template_model.ipynb      # notebook template every model follows
├── centroid.ipynb  knn.ipynb  lr.ipynb  nn.ipynb   # one notebook per model
├── results/                  # results_<model>.json, preds_<model>.npy, results_table.csv, error_overlap.csv
├── figures/                  # tuning curves, confusion matrices, comparison plots
└── docs/TEAM_GUIDE.md        # team workflow and conventions
```

## Reproduce

```bash
git clone https://github.com/Francis3250/cs178-fashion-mnist.git
cd cs178-fashion-mnist
pip install -r requirements.txt
jupyter notebook          # run centroid.ipynb, knn.ipynb, lr.ipynb, nn.ipynb
python combine_results.py # rebuild the comparison table and figures
```

No download is needed: the split is included in the repository. Seeds are fixed at 42.

## Team

| Member | Contribution |
|---|---|
| **Wentai Yan** | Project lead: designed the shared data split, the common evaluation/plotting pipeline and the repository workflow; implemented and tuned logistic regression; edited and submitted the final report |
| Haidong Yan | k-nearest neighbors; dataset exploration |
| Ziqi Diao | Nearest centroid baseline; results comparison |
| Charles Yeh | MLP neural network; error analysis |

## Tech stack

Python · NumPy · scikit-learn · Matplotlib · Jupyter · Git/GitHub

## References

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms.* arXiv:1708.07747.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR, 12, 2825–2830.
- Lin, X., et al. (2018). *All-optical machine learning using diffractive deep neural networks.* Science, 361(6406), 1004–1008.
