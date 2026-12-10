# CS 178 Final Project — Team Guide (Fashion-MNIST)

## 1. Files

| File | What it is |
|---|---|
| `fashion_mnist_split.npz` | The shared data. Everyone uses this file — do not re-download or re-split. |
| `load_data.py` | `load_data()` returns the split, pixels already scaled to [0, 1] |
| `evaluate.py` | `save_results`, `plot_tuning_curve`, `plot_confusion` — use these so all outputs have the same format |
| `template_model.ipynb` | Copy it to your own notebook and fill in the TODOs |
| `combine_results.py` | Merges everyone's results into the final table and figures (Section 5) |
| `make_split.py` | How the split was made (already run; no need to run it again) |

Set-up: `git clone` the repo, then open `template_model.ipynb` from inside the repo folder.

Put all of them in the same folder as your notebook.

## 2. Data (fixed)

- Fashion-MNIST official split: 60,000 train / 10,000 test
- The 60k train set is split **stratified, random_state=42** into
  **48,000 train / 12,000 validation**
- Each image is flattened to 784 values, scaled to [0, 1]
- Labels 0–9; names in `class_names`
- **Do not use `X_test` / `y_test` until the final evaluation.**

## 3. Workflow (same for everyone)

1. **Tune:** train on `X_train`, compare hyperparameter values on `X_val`
2. **Retrain:** train the best setting on `X_train` only (not train + val)
3. **Test once:** predict `X_test` one time, then call `save_results`
4. Seed = **42** wherever a model has randomness (`random_state=42`)
5. Extra preprocessing (scaling, PCA, ...) is fine, but **fit it on `X_train` only**, and write it in `notes`

Tuning more than one hyperparameter? Use a small grid, plot the most important one with
`plot_tuning_curve`, and list every value you tried in `hyperparams_searched`.

## 4. Who does what

| Key | Model | Owner | Report section |
|---|---|---|---|
| `knn` | k-Nearest Neighbors | Haidong Yan | 2. Data Description |
| `lr` | Logistic Regression | Wentai Yan | 4. Experimental Setup |
| `centroid` | Nearest Centroid (baseline; + Decision Tree `tree` if time) | Ziqi Diao | 5. Experimental Results |
| `nn` | Neural Network (MLP / small CNN) | Charles Yeh | 6. Insights |

Sections 1 (Summary), 3 (Classifiers: everyone writes 1–2 sentences + hyperparameter ranges for their own model) and 7 (Contributions): split at the end.

## 5. What each person hands in

Created automatically in `results/` and `figures/` by `evaluate.py`:

| File | Content |
|---|---|
| `results/results_<key>.json` | searched + best hyperparameters, train/val/test accuracy, per-class test accuracy, training time, notes |
| `results/preds_<key>.npy` | 10,000 test predictions, same order as `y_test` |
| `figures/tuning_<key>.png` | train + validation accuracy vs. hyperparameter |
| `figures/cm_<key>.png` | test confusion matrix with class names |

Commit these 4 files + your notebook to the repo (see the README in the repository root for git commands).
The Section 5 owner then runs `%run combine_results.py` to build the results table, the accuracy bar chart, the per-class chart and the error-overlap figure.

## 6. Environment

- Python with numpy, scikit-learn, matplotlib (PyTorch only for the CNN)
- Write down your scikit-learn version in your notebook (`import sklearn; sklearn.__version__`) — the report should mention the software used

## 7. Internal deadlines

| What | When |
|---|---|
| Everyone has the data running | Fri Dec 4 |
| Results files committed (json, npy, 2 PNGs, notebook) | Mon Dec 7 |
| Section drafts in the shared Google Doc | Wed Dec 9 |
| Final PDF submitted (by Wentai) — one day of buffer before the Dec 11 deadline | Thu Dec 10 |
