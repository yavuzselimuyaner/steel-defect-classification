"""Step 8 - two more production lines: GC10-DET and S3D (via SteelDefectX).

Same protocol as step 6: NEU-trained models, 6-way prediction, no retraining. NEU copies
inside SteelDefectX are removed first. S3D contains both bright and dark scratches, which
tests the polarity explanation from step 6 within a single dataset. Finally, frozen
ImageNet features + logistic regression are adapted with k labelled images per group.
"""
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from defect.data import CLASS_NAMES, CLASSES, FIGURES, MODELS, RESULTS
from defect.explain import load_checkpoint
from defect.models import ResNet18Gray
from defect.plots import INK, INK_2, MUTED, SERIES, SURFACE, plt, save
from defect.steeldefectx import GROUPS, load_steeldefectx
from defect.train import load_tensors, normalize, predict_logits

torch.set_num_threads(12)
SEEDS = (0, 1, 2)
NETS = {"Small CNN": "cnn", "Small CNN + photometric aug.": "cnn_photometric",
        "Small CNN + photometric + inversion aug.": "cnn_invert", "ResNet-18 fine-tuned": "resnet18"}
GROUP_ORDER = [g for g, _ in GROUPS.values()]
SHOTS = (5, 10, 25)

X, groups, labels, files, removed = load_steeldefectx()
data, mean, std = load_tensors()
print(f"SteelDefectX: removed {removed} NEU copies, testing on {len(files)} images")
print(pd.Series(groups).value_counts().reindex(GROUP_ORDER).to_string())

dark = groups == "S3D dark scratch"
X_inv = X.clone()
X_inv[dark] = 255 - X_inv[dark]

rows, preds = [], {}
for name, prefix in NETS.items():
    for seed in SEEDS:
        model, _, m, s = load_checkpoint(MODELS / f"{prefix}_seed{seed}.pt")
        for variant, x in (("as is", X), ("dark scratches inverted", X_inv)):
            pred = predict_logits(model, x, m, s).argmax(1).numpy()
            if variant == "as is":
                preds[(name, seed)] = pred
            for g in GROUP_ORDER:
                sel = groups == g
                if variant == "as is" or g == "S3D dark scratch":
                    rows.append({"model": name, "seed": seed, "variant": variant, "group": g,
                                 "accuracy": (pred[sel] == labels[sel]).mean()})

# Frozen ImageNet features: NEU only (k = 0) and with k labelled images per group
net = ResNet18Gray().eval()
with torch.no_grad():
    def feats(x):
        return torch.cat([net.features(normalize(x[i:i + 64], mean, std)) for i in range(0, len(x), 64)]).numpy()
    f_neu, f_x = feats(data["train"][0]), feats(X)
y_neu = data["train"][1].numpy()
for k in (0,) + SHOTS:
    for seed in SEEDS if k else (0,):
        rng = np.random.default_rng(200 + seed)
        support = np.concatenate([rng.choice(np.flatnonzero(groups == g), k, replace=False)
                                  for g in GROUP_ORDER]) if k else np.array([], int)
        reps = max(1, round(0.25 * len(f_neu) / len(support))) if k else 0
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(
            np.concatenate([f_neu] + [f_x[support]] * reps), np.concatenate([y_neu] + [labels[support]] * reps))
        pred = clf.predict(f_x)
        query = np.setdiff1d(np.arange(len(X)), support)
        for g in GROUP_ORDER:
            sel = query[groups[query] == g]
            rows.append({"model": "Frozen ResNet-18 + logistic regression", "seed": seed,
                         "variant": f"k = {k}", "group": g, "accuracy": (pred[sel] == labels[sel]).mean()})

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "08_steeldefectx.csv", index=False)
table = df.groupby(["model", "variant", "group"], sort=False)["accuracy"].mean().unstack("group")
table = table[[g for g in GROUP_ORDER if g in table.columns]]
print("\naccuracy per group (mean over seeds; 6-way prediction):")
print((table * 100).round(1).to_string())

# Figure: zero-shot accuracy per group and model
zs = df[df["variant"] == "as is"].groupby(["model", "group"])["accuracy"].agg(["mean", "min", "max"])
fig, ax = plt.subplots(figsize=(11, 4.2))
width = 0.8 / len(NETS)
for i, (name, color) in enumerate(zip(NETS, SERIES)):
    for j, g in enumerate(GROUP_ORDER):
        v = zs.loc[(name, g)]
        x = j + (i - (len(NETS) - 1) / 2) * width
        ax.bar(x, v["mean"], width * 0.9, color=color, label=name if j == 0 else None)
        ax.plot([x, x], [v["min"], v["max"]], color=INK_2, lw=1)
ax.set_xticks(range(len(GROUP_ORDER)),
              [f"{g}\n→ NEU {CLASS_NAMES[GROUPS[p][1]].lower()}" for p, (g, _) in zip(GROUPS, GROUPS.values())],
              fontsize=8.5)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.16), fontsize=8.5)
ax.set_ylabel("Accuracy (6-way)")
fig.text(0.01, -0.06, "NEU-trained models, no adaptation. Bar = mean over 3 seeds, line = min-max. "
         f"{removed} NEU images contained in SteelDefectX were removed before testing.", color=MUTED, fontsize=8.5)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
save(fig, FIGURES / "08_steeldefectx_accuracy.png")

# Figure: where each group ends up (ResNet-18, 3 seeds pooled)
blues = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                "#256abf", "#184f95", "#0d366b"])
counts = np.zeros((len(GROUP_ORDER), len(CLASSES)))
for seed in SEEDS:
    p = preds[("ResNet-18 fine-tuned", seed)]
    for r, g in enumerate(GROUP_ORDER):
        counts[r] += np.bincount(p[groups == g], minlength=len(CLASSES))
share = counts / counts.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.imshow(share, cmap=blues, vmin=0, vmax=1, aspect="auto")
for r in range(len(GROUP_ORDER)):
    for c in range(len(CLASSES)):
        if share[r, c] >= 0.005:
            ax.text(c, r, f"{share[r, c]:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if share[r, c] > 0.55 else INK)
for r, (_, neu) in enumerate(GROUPS.values()):
    ax.add_patch(plt.Rectangle((CLASSES.index(neu) - 0.5, r - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=2))
ax.set_xticks(range(len(CLASSES)), [CLASS_NAMES[c] for c in CLASSES], rotation=30, ha="right")
ax.set_yticks(range(len(GROUP_ORDER)), [f"{g} (n={int((groups == g).sum())})" for g in GROUP_ORDER])
ax.set_xlabel("Predicted NEU class")
ax.grid(False)
ax.set_title("GC10 / S3D images through the NEU-trained ResNet-18 (3 seeds pooled)", loc="left")
fig.text(0.01, -0.04, "Orange box = the corresponding NEU class.", color=MUTED, fontsize=8.5)
save(fig, FIGURES / "08_steeldefectx_confusion.png")
print("figures written")
