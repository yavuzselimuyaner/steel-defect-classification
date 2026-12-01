"""GC10-DET and S3D images taken from the SteelDefectX collection (Hugging Face), out-of-domain tests only.

SteelDefectX merges NEU, GC10-DET, X-SDD and S3D. Its "Inclusion" and "Bright scratch" classes
contain the 300 NEU inclusion and 300 NEU scratch images; those are detected by pixel
correlation with NEU and removed, so no image the models were trained on is tested.
"""
import glob
import os

import numpy as np
import torch
from PIL import Image

from .data import CLASSES, DATA_DIR, ROOT

SDX_DIR = ROOT / "external" / "SteelDefectX"
# filename prefix: (group shown in results, NEU class it corresponds to)
GROUPS = {
    "in": ("GC10 inclusion", "inclusion"),
    "rp": ("GC10 rolled pit", "pitted_surface"),
    "bs": ("S3D bright scratch", "scratches"),
    "ds": ("S3D dark scratch", "scratches"),
    "Isc": ("S3D iron scale compression", "rolled-in_scale"),
}
NEU_COPY_THRESHOLD = 0.98  # NEU copies correlate > 0.99; the closest other images < 0.98


def _thumb(img):
    t = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-8)


def neu_copy_scores(files):
    """Highest correlation of each image's 32x32 thumbnail with any NEU image."""
    neu = np.stack([_thumb(Image.open(f)) for f in sorted(glob.glob(str(DATA_DIR / "IMAGES" / "*.jpg")))])
    return np.stack([_thumb(Image.open(f)) for f in files]) @ neu.T


def load_steeldefectx():
    """(uint8 images (n, 1, 200, 200), group names, NEU labels, file paths, number of NEU copies removed)."""
    files = sorted(f for f in glob.glob(str(SDX_DIR / "*" / "*.jpg"))
                   if os.path.basename(f).rsplit("_", 1)[0] in GROUPS)
    keep = neu_copy_scores(files).max(1) <= NEU_COPY_THRESHOLD
    removed = int((~keep).sum())
    files = [f for f, k in zip(files, keep) if k]
    prefix = [os.path.basename(f).rsplit("_", 1)[0] for f in files]
    groups = np.array([GROUPS[p][0] for p in prefix])
    labels = np.array([CLASSES.index(GROUPS[p][1]) for p in prefix])
    X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("L").resize((200, 200), Image.BILINEAR))
                                   for f in files])).unsqueeze(1)
    return X, groups, labels, files, removed
