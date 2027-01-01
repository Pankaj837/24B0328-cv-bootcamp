"""Shared data loading, model building, and metric utilities for all tasks.

All scripts in code/ are run from the code/ directory (or anywhere, paths are
resolved relative to this file's parent's parent = project root).
"""
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
LOG_DIR = os.path.join(ROOT, "logs")
PRED_DIR = os.path.join(ROOT, "predictions")

sys.path.insert(0, ROOT)
from model import ResNet18  # noqa: E402

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

NUM_CLASSES = 10

torch.backends.cudnn.benchmark = True


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(device, seed=None):
    if seed is not None:
        set_seed(seed)
    net = ResNet18(num_classes=NUM_CLASSES)
    return net.to(device)


# ---------------------------------------------------------------- data
def load_arrays():
    train_images = np.load(os.path.join(DATA_DIR, "train_images.npy"))
    test_images = np.load(os.path.join(DATA_DIR, "test_images.npy"))
    return train_images, test_images


def load_labels():
    import csv
    idx, noisy, synth, clean = [], [], [], []
    with open(os.path.join(DATA_DIR, "labels.csv"), newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r)  # header
        for row in r:
            idx.append(int(row[0]))
            noisy.append(int(row[1]))
            synth.append(int(row[2]))
            clean.append(int(row[3]))
    n = max(idx) + 1
    noisy_arr = np.zeros(n, dtype=np.int64)
    synth_arr = np.zeros(n, dtype=np.int64)
    clean_arr = np.zeros(n, dtype=np.int64)
    for i, no, sy, cl in zip(idx, noisy, synth, clean):
        noisy_arr[i] = no
        synth_arr[i] = sy
        clean_arr[i] = cl
    return {"noisy": noisy_arr, "synthetic": synth_arr, "clean": clean_arr}


def load_idx_file(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return np.array([int(line) for line in f if line.strip()], dtype=np.int64)


def load_classes():
    with open(os.path.join(DATA_DIR, "classes.txt"), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# ---------------------------------------------------------------- batching
# Batches are built directly from the in-memory numpy arrays with vectorized
# tensor ops (no torch Dataset/DataLoader, no multiprocessing). On Windows,
# DataLoader workers use the "spawn" start method, so every worker is a cold
# new process that must reload the entire PyTorch library from scratch (no
# fork/copy-on-write); under this pipeline's long-running, many-sequential-
# training-runs workload that repeatedly caused Windows shared-memory and
# out-of-memory crashes. Vectorizing augmentation over the
# whole batch at once is both simpler and faster than per-sample Dataset
# items, and sidesteps the multiprocessing failure mode entirely.
_MEAN_T = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
_STD_T = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)


def _batched_random_crop_pad4(imgs):
    # imgs: (B,3,32,32) float tensor. Pad 4 each side (reflect), then an
    # independent random 32x32 crop per sample.
    b = imgs.shape[0]
    padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")  # (B,3,40,40)
    tops = torch.randint(0, 9, (b,))
    lefts = torch.randint(0, 9, (b,))
    out = torch.empty_like(imgs)
    for i in range(b):
        out[i] = padded[i, :, tops[i]:tops[i] + 32, lefts[i]:lefts[i] + 32]
    return out


def _batched_random_hflip(imgs):
    mask = torch.rand(imgs.shape[0]) < 0.5
    imgs[mask] = imgs[mask].flip(-1)
    return imgs


def make_batch(images_arr, labels_arr, batch_indices, train_aug=False):
    """images_arr: full (N,32,32,3) uint8 numpy array. batch_indices: 1D int
    array of real indices into images_arr. Returns (imgs, labels, batch_indices)
    as CPU tensors (imgs normalized float32 (B,3,32,32); labels int64 or None)."""
    batch_indices = np.asarray(batch_indices, dtype=np.int64)
    imgs_u8 = images_arr[batch_indices]  # (B,32,32,3) uint8
    imgs = torch.from_numpy(np.ascontiguousarray(imgs_u8)).permute(0, 3, 1, 2).float() / 255.0
    if train_aug:
        imgs = _batched_random_crop_pad4(imgs)
        imgs = _batched_random_hflip(imgs)
    imgs = (imgs - _MEAN_T) / _STD_T
    labels = torch.from_numpy(labels_arr[batch_indices]).long() if labels_arr is not None else None
    return imgs, labels, batch_indices


def iter_batches(indices, batch_size, shuffle=False):
    """Yields batch_indices (1D numpy int array) slices over `indices`."""
    idx = np.asarray(indices, dtype=np.int64)
    if shuffle:
        idx = idx[np.random.permutation(len(idx))]
    for start in range(0, len(idx), batch_size):
        yield idx[start:start + batch_size]


# ---------------------------------------------------------------- losses
class GCELoss(nn.Module):
    """Generalized Cross Entropy (Zhang & Sabuncu, 2018). q in (0,1]; q->0 recovers CE."""

    def __init__(self, q=0.7):
        super().__init__()
        self.q = q

    def forward(self, logits, targets, reduction="mean"):
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.view(-1, 1)).clamp(min=1e-7).squeeze(1)
        loss = (1.0 - pt.pow(self.q)) / self.q
        if reduction == "none":
            return loss
        return loss.mean()


def make_loss(name, **kwargs):
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=kwargs.get("smoothing", 0.0))
    if name == "gce":
        return GCELoss(q=kwargs.get("q", 0.7))
    raise ValueError(f"unknown loss {name}")


# ---------------------------------------------------------------- metrics
def accuracy_from_logits(logits, targets):
    pred = logits.argmax(1)
    return (pred == targets).float().mean().item()


def auroc(scores, pos_mask):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(pos_mask.astype(int), scores)


def least_suspicious(scores, n_keep):
    """Positions of the n_keep lowest noise scores (the samples the filter keeps)."""
    return np.argsort(scores, kind="stable")[:n_keep]


def precision_at_k(scores, pos_mask, k):
    order = np.argsort(-scores)
    topk = order[:k]
    return float(pos_mask[topk].sum()) / k
