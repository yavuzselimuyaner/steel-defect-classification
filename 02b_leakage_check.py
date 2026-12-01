"""Overfitting / leakage check: are test images near-copies of training images?

Exact duplicates were removed in step 1. Here every test image is compared with every
training image in the feature space of an ImageNet ResNet-18 (cosine similarity), and
the nearest pairs are shown so they can be inspected by eye.
"""
import numpy as np
import pandas as pd
import torch

from defect.data import BLOCK, CLASSES, FIGURES, RESULTS
from defect.models import ResNet18Gray
from defect.plots import BLUE, INK_2, MUTED, ORANGE, plt, save
from defect.train import load_tensors, normalize

torch.set_num_threads(6)
data, mean, std = load_tensors()
model = ResNet18Gray().eval()
feats = {}
with torch.no_grad():
    for split in ("train", "val", "test"):
        x = data[split][0]
        f = torch.cat([model.features(normalize(x[i:i + 64], mean, std)) for i in range(0, len(x), 64)])
        feats[split] = torch.nn.functional.normalize(f, dim=1).numpy()

# Empirical justification for the block split: NEU-DET provides no coil/production-block metadata,
# so we check whether consecutive filename numbers within a class are more similar than distant ones.
all_df = pd.concat([data[s][2] for s in ("train", "val", "test")], ignore_index=True)
all_f = np.concatenate([feats[s] for s in ("train", "val", "test")], axis=0)
all_df["idx_num"] = all_df["file"].str.extract(r"_(\d+)\.jpg")[0].astype(int)
lag_sims = {d: [] for d in range(1, 51)}
far_sims = []
for cls in CLASSES:
    sub = all_df[all_df["cls"] == cls].sort_values("idx_num")
    f_cls = all_f[sub.index.to_numpy()]
    nums = sub["idx_num"].to_numpy()
    S = f_cls @ f_cls.T
    diff = np.abs(nums[:, None] - nums[None, :])
    iu = np.triu_indices(len(nums), k=1)
    d_vals, s_vals = diff[iu], S[iu]
    for d in lag_sims:
        m = d_vals == d
        if m.any():
            lag_sims[d].append(s_vals[m])
    far_sims.append(s_vals[d_vals > 50])
lag_rows = [{"lag": d, "mean_cosine": float(np.concatenate(v).mean())} for d, v in lag_sims.items()]
far_mean = float(np.concatenate(far_sims).mean())
lag_df = pd.DataFrame(lag_rows)
lag_df.to_csv(RESULTS / "02b_lag_similarity.csv", index=False)
print("Within-class cosine similarity vs. filename index gap (proxy for sequential strip frames):")
for d in (1, 2, 5, 10, 20, 30):
    print(f"  gap = {d:2d}: {lag_df.loc[lag_df['lag'] == d, 'mean_cosine'].item():.3f}")
print(f"  gap > 50 (baseline): {far_mean:.3f}\n")

fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.plot(lag_df["lag"], lag_df["mean_cosine"], color=BLUE, label="Within-class mean cosine similarity")
ax.axhline(far_mean, color=MUTED, ls="--", lw=1.2, label=f"Distant pairs (gap > 50): {far_mean:.3f}")
ax.axvline(BLOCK, color=ORANGE, ls=":", lw=1.5, label=f"Block size = {BLOCK}")
ax.set_xlabel("Filename index difference within the same class")
ax.set_ylabel("ResNet-18 cosine similarity")
ax.set_title("Consecutive NEU-DET image numbers are near-duplicate strip frames", loc="left")
ax.legend(fontsize=8.5)
FIGURES.mkdir(parents=True, exist_ok=True)
save(fig, FIGURES / "02b_lag_similarity.png")

sim_test = feats["test"] @ feats["train"].T            # test vs train
sim_train = feats["train"] @ feats["train"].T          # train vs train, as a reference
np.fill_diagonal(sim_train, -1)
nn_test, nn_train = sim_test.max(1), sim_train.max(1)
print(f"nearest training neighbour, cosine similarity (1 = identical features)")
print(f"  test  -> train: median {np.median(nn_test):.3f}, 99th pct {np.percentile(nn_test, 99):.3f}, max {nn_test.max():.3f}")
print(f"  train -> train: median {np.median(nn_train):.3f}, 99th pct {np.percentile(nn_train, 99):.3f}, max {nn_train.max():.3f}")
for t in (0.99, 0.98, 0.97):
    print(f"  test images with a training neighbour above {t}: {(nn_test > t).sum()} / {len(nn_test)}")

# Show the 6 most similar test/train pairs
test_df, train_df = data["test"][2], data["train"][2]
order = np.argsort(-nn_test)[:6]
fig, axes = plt.subplots(2, 6, figsize=(12, 4.6))
for c, i in enumerate(order):
    j = sim_test[i].argmax()
    for r, (img, name) in enumerate([(data["test"][0][i, 0], "test: " + test_df["file"][i]),
                                     (data["train"][0][j, 0], "train: " + train_df["file"][j])]):
        ax = axes[r, c]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name, fontsize=7.5, color=INK_2)
        ax.axis("off")
    axes[1, c].text(0.5, -0.12, f"similarity {nn_test[i]:.3f}", transform=axes[1, c].transAxes,
                    ha="center", fontsize=8.5)
fig.suptitle("Six test images most similar to a training image (top: test, bottom: its nearest training image)", y=1.0)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
save(fig, FIGURES / "02b_nearest_pairs.png")

# Does accuracy hold up on the test images that are least similar to the training set?
import pandas as pd
pred = pd.read_csv(RESULTS / "02_test_predictions.csv")
correct = np.mean([(pred[f"cnn_seed{s}_pred"] == pred["label"]).to_numpy() for s in range(3)], axis=0)
q = pd.qcut(nn_test, 4, labels=["least similar 25%", "2nd quarter", "3rd quarter", "most similar 25%"])
print("\nSmall CNN test accuracy by similarity to the training set:")
print(pd.Series(correct).groupby(q, observed=True).mean().round(4).to_string())
