# CS 178 Final Project — Classification on Fashion-MNIST

Team: Haidong Yan (kNN) · Wentai Yan (Logistic Regression) · Ziqi Diao (Nearest Centroid) · Charles Yeh (Neural Network)

**Read `TEAM_GUIDE.md` first** — it has the data split, the workflow and what each person hands in.

## Quick start

```bash
git clone <repo-url>
cd <repo-folder>
jupyter notebook
```

1. Copy `template_model.ipynb` → `<key>.ipynb` (`knn`, `lr`, `centroid`, `nn`)
2. Fill in the TODOs and run it
3. Commit your notebook and your outputs:

```bash
git pull
git add <key>.ipynb results/results_<key>.json results/preds_<key>.npy figures/tuning_<key>.png figures/cm_<key>.png
git commit -m "<key>: results"
git push
```

Only commit **your own** files, and always `git pull` before you push, so we don't overwrite each other.

## Data

`fashion_mnist_split.npz` is already in the repo (no download needed):

```python
from load_data import load_data
X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_data()
# train 48000 x 784, val 12000 x 784, test 10000 x 784, pixels in [0, 1]
```

Source: [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) (official train/test files, MD5 verified). Split made with `make_split.py` (stratified, `random_state=42`).
