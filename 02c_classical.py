"""Step 2c - conventional ML: logistic regression, SVM and random forest on texture features.

Hand-crafted texture descriptors (multi-scale LBP histograms + GLCM statistics) are computed
on the full 200x200 images. Hyperparameters are chosen on the validation set; the test set
is scored once. The random forest is trained with three seeds, like the neural models.
"""
import time
from itertools import product

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from defect.data import DATA_DIR, RESULTS, load_gray, load_splits
from defect.train import confusion, scores

SEEDS = (0, 1, 2)
LBP_SCALES = ((8, 1), (16, 2), (24, 3))  # (neighbours, radius)
GLCM_DISTANCES = (1, 2, 4, 8)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


def texture_features(img):
    """Rotation-invariant uniform LBP histograms at 3 scales + GLCM statistics averaged over angles."""
    feats = []
    for p, r in LBP_SCALES:
        codes = local_binary_pattern(img, p, r, method="uniform").astype(int)
        feats.append(np.bincount(codes.ravel(), minlength=p + 2) / codes.size)
    glcm = graycomatrix(img // 4, GLCM_DISTANCES, GLCM_ANGLES, levels=64, symmetric=True, normed=True)
    feats.append(np.concatenate([graycoprops(glcm, prop).mean(1) for prop in GLCM_PROPS]))
    return np.concatenate(feats)


MODELS = {
    "Texture features → logistic regression": (
        lambda C, seed: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)),
        {"C": [0.01, 0.1, 1, 10, 100]}, (0,)),
    "Texture features → SVM (RBF)": (
        lambda C, gamma, seed: make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma)),
        {"C": [0.1, 1, 10, 100, 1000], "gamma": [0.001, 0.003, 0.01, 0.03, 0.1]}, (0,)),
    "Texture features → random forest": (
        lambda max_features, min_samples_leaf, seed: RandomForestClassifier(
            n_estimators=500, max_features=max_features, min_samples_leaf=min_samples_leaf,
            n_jobs=-1, random_state=seed),
        {"max_features": ["sqrt", 0.2, 0.5], "min_samples_leaf": [1, 2, 5]}, SEEDS),
}


def select(make, grid, seed, X, y):
    """Fit every grid point on train; keep the one with the best validation accuracy."""
    best = None
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        t0 = time.time()
        clf = make(**params, seed=seed).fit(X["train"], y["train"])
        seconds = time.time() - t0
        acc = (clf.predict(X["val"]) == y["val"]).mean()
        if best is None or acc > best["val_acc"]:
            best = {"val_acc": acc, "params": params, "clf": clf, "seconds": seconds}
    return best


def main():
    splits = load_splits()
    t0 = time.time()
    feats = np.stack([texture_features(load_gray(DATA_DIR / "IMAGES" / f)) for f in splits["file"]])
    print(f"{feats.shape[1]} texture features for {len(feats)} images in {time.time() - t0:.0f}s", flush=True)
    X = {s: feats[(splits["split"] == s).to_numpy()] for s in ("train", "val", "test")}
    y = {s: splits.loc[splits["split"] == s, "label"].to_numpy() for s in ("train", "val", "test")}

    rows = []
    for name, (make, grid, seeds) in MODELS.items():
        for seed in seeds:
            best = select(make, grid, seed, X, y)
            for split in ("val", "test"):
                pred = best["clf"].predict(X[split])
                rows.append({"model": name, "seed": seed, "split": split,
                             "params": best["params"], "fit_seconds": best["seconds"], **scores(y[split], pred)})
            if "SVM" in name:
                np.save(RESULTS / "02c_confusion_svm.npy", confusion(y["test"], best["clf"].predict(X["test"])))
            print(f"done {name} seed {seed}: {best['params']}", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "02c_runs.csv", index=False)
    summary = (runs[runs["split"] == "test"].groupby("model", sort=False)[["accuracy", "macro_f1", "fit_seconds"]]
               .agg(["mean", "std", "count"]))
    print("\nTEST SET (mean / std over seeds)\n", summary.round(4).to_string())


if __name__ == "__main__":
    main()
