"""Step 3b - per-class recall and confusion analysis across all models on identical test samples.

Evaluates every model (MLP, LBP+GLCM LR/SVM/RF, Small CNN, fine-tuned ResNet-18) on the
exact same test split (`results/<split>/splits.csv`), reports per-class recall alongside
accuracy and macro F1, lists the most frequent misclassifications, and plots a summary heatmap.
"""
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import recall_score

from defect.data import CLASS_NAMES, CLASSES, DATA_DIR, FIGURES, MODELS, RESULTS, load_gray, load_splits
from defect.explain import load_checkpoint
from defect.plots import INK, INK_2, MUTED, plt, save
from defect.train import confusion, load_tensors, predict_logits, scores

SEEDS = (0, 1, 2)


def _load_classical_module():
    spec = importlib.util.spec_from_file_location("classical", Path(__file__).with_name("02c_classical.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_num_threads(6)
    splits = load_splits()
    data, mean, std = load_tensors()
    X_test, y_test_t, _ = data["test"]
    y_test = y_test_t.numpy()

    per_class_rows = []
    confusions = {}

    # 1. Classical models (re-fit with validation-selected hyperparameters from 02c_runs.csv)
    classical = _load_classical_module()
    runs_c = pd.read_csv(RESULTS / "02c_runs.csv")
    runs_c = runs_c[runs_c["split"] == "test"]
    feats = np.stack([classical.texture_features(load_gray(DATA_DIR / "IMAGES" / f)) for f in splits["file"]])
    X_tr = feats[(splits["split"] == "train").to_numpy()]
    y_tr = splits.loc[splits["split"] == "train", "label"].to_numpy()
    X_te = feats[(splits["split"] == "test").to_numpy()]

    for name, (make, _, seeds) in classical.MODELS.items():
        cm_sum = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for seed in seeds:
            row = runs_c[(runs_c["model"] == name) & (runs_c["seed"] == seed)].iloc[0]
            params = ast.literal_eval(row["params"])
            clf = make(**params, seed=seed).fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            cm_sum += confusion(y_test, pred)
            rec = recall_score(y_test, pred, labels=list(range(len(CLASSES))), average=None)
            sc = scores(y_test, pred)
            per_class_rows.append({"model": name, "seed": seed, **sc,
                                   **{cls: rec[i] for i, cls in enumerate(CLASSES)}})
        confusions[name] = cm_sum

    # 2. MLP (from saved 02_test_predictions.csv)
    pred_df = pd.read_csv(RESULTS / "02_test_predictions.csv")
    assert np.array_equal(pred_df["label"].to_numpy(), y_test), "Test split mismatch in 02_test_predictions.csv"
    cm_mlp = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for seed in SEEDS:
        pred = pred_df[f"mlp_seed{seed}_pred"].to_numpy()
        cm_mlp += confusion(y_test, pred)
        rec = recall_score(y_test, pred, labels=list(range(len(CLASSES))), average=None)
        per_class_rows.append({"model": "MLP (64×64 pixels)", "seed": seed, **scores(y_test, pred),
                               **{cls: rec[i] for i, cls in enumerate(CLASSES)}})
    confusions["MLP (64×64 pixels)"] = cm_mlp

    # 3. Small CNN and fine-tuned ResNet-18 (from saved checkpoints)
    for name, prefix in (("Small CNN", "cnn"), ("ResNet-18 fine-tuned", "resnet18")):
        cm_sum = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for seed in SEEDS:
            model, _, m, s = load_checkpoint(MODELS / f"{prefix}_seed{seed}.pt")
            pred = predict_logits(model, X_test, m, s).argmax(1).numpy()
            cm_sum += confusion(y_test, pred)
            rec = recall_score(y_test, pred, labels=list(range(len(CLASSES))), average=None)
            per_class_rows.append({"model": name, "seed": seed, **scores(y_test, pred),
                                   **{cls: rec[i] for i, cls in enumerate(CLASSES)}})
        confusions[name] = cm_sum

    df = pd.DataFrame(per_class_rows)
    df.to_csv(RESULTS / "03b_per_class_recall.csv", index=False)
    np.savez(RESULTS / "03b_confusions.npz", **confusions)

    model_order = [
        "MLP (64×64 pixels)",
        "Texture features → logistic regression",
        "Texture features → SVM (RBF)",
        "Texture features → random forest",
        "Small CNN",
        "ResNet-18 fine-tuned",
    ]
    summary = df.groupby("model", sort=False)[CLASSES + ["accuracy", "macro_f1"]].mean().loc[model_order]
    print(f"Per-class recall on identical test set (n={len(y_test)}, {len(y_test)//len(CLASSES)} per class):\n")
    print((summary * 100).round(1).to_string())

    print("\nTop off-diagonal confusions (pooled over seeds):")
    for name in model_order:
        cm = confusions[name].copy()
        np.fill_diagonal(cm, 0)
        total_err = int(cm.sum())
        if total_err == 0:
            print(f"  {name}: 0 errors")
            continue
        pairs = sorted(((cm[r, c], r, c) for r in range(len(CLASSES)) for c in range(len(CLASSES)) if cm[r, c] > 0),
                       reverse=True)[:3]
        top_txt = ", ".join(f"{CLASS_NAMES[CLASSES[r]]} → {CLASS_NAMES[CLASSES[c]]} ({n})" for n, r, c in pairs)
        print(f"  {name} ({total_err} total errors): {top_txt}")

    # Heatmap of per-class recall across all 6 models
    blues = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                    "#256abf", "#184f95", "#0d366b"])
    mat = summary[CLASSES].to_numpy()
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.imshow(mat, cmap=blues, vmin=0.35, vmax=1.0, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.1%}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.72 else INK)
    ax.set_xticks(range(len(CLASSES)), [CLASS_NAMES[c] for c in CLASSES], rotation=25, ha="right")
    ax.set_yticks(range(len(model_order)), model_order)
    ax.grid(False)
    ax.set_title("Per-class test recall across models (block split, identical 360 test images)", loc="left")
    fig.text(0.01, -0.04, "Mean over 3 seeds for MLP, Random Forest, Small CNN and ResNet-18; single run for LR and SVM.",
             color=MUTED, fontsize=8.5)
    FIGURES.mkdir(parents=True, exist_ok=True)
    save(fig, FIGURES / "03b_per_class_recall.png")
    print("\nsaved results and figure")


if __name__ == "__main__":
    main()
