"""Generic training/evaluation engine shared by all task scripts.

Design notes:
- All image arrays stay in memory as numpy uint8. Batches are built directly
  via common.make_batch()/iter_batches() with vectorized tensor ops -- no
  torch Dataset/DataLoader, no multiprocessing. (An earlier version used a
  multi-worker DataLoader for speed; on Windows this repeatedly crashed the
  long-running, many-sequential-training-runs pipeline with shared-memory
  and out-of-memory errors, because every spawned worker is a cold process
  that must reload all of PyTorch from scratch. Vectorizing augmentation
  over the whole batch at once sidesteps this failure mode entirely while
  still being fast.)
- Checkpointing is resumable: each run writes checkpoints/<run_name>/latest.pt
  every epoch (model+optimizer+scheduler+epoch) and a DONE marker when
  finished, so a re-invocation of the same config just returns the cached
  result instead of re-training.
- Optimizer/schedule/augmentation are fixed across every run per the problem's
  rules ("keep them identical ... unless the change is the method being
  tested"): SGD+momentum+nesterov, weight_decay, cosine LR, batch 128,
  random-crop(pad4)+hflip augmentation.
"""
import csv
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from common import (CKPT_DIR, LOG_DIR, build_model, get_device, iter_batches,
                     load_arrays, load_classes, load_idx_file, load_labels, make_batch, make_loss,
                     set_seed)

BATCH_SIZE = 128
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4


@dataclass
class Context:
    train_images: np.ndarray
    test_images: np.ndarray
    labels: dict
    train_idx: np.ndarray
    val_idx: np.ndarray
    classes: list
    device: torch.device


def build_context():
    train_images, test_images = load_arrays()
    labels = load_labels()
    train_idx = load_idx_file("train_idx.txt")
    val_idx = load_idx_file("val_idx.txt")
    classes = load_classes()
    device = get_device()
    return Context(train_images, test_images, labels, train_idx, val_idx, classes, device)


@dataclass
class RunConfig:
    run_name: str
    label_source: str  # 'clean' | 'noisy' | 'synthetic'
    train_indices: np.ndarray
    epochs: int = 60
    seed: int = 0
    loss_name: str = "ce"
    loss_kwargs: dict = field(default_factory=dict)
    log_dynamics: bool = False
    track_per_sample_loss: bool = False
    cache_test_preds_every_epoch: bool = False
    force_restart: bool = False


def _run_dirs(run_name):
    ckpt_dir = os.path.join(CKPT_DIR, run_name)
    log_dir = os.path.join(LOG_DIR, run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    return ckpt_dir, log_dir


def _predict(model, images, indices, device, batch_size=512):
    model.eval()
    preds = np.zeros(len(indices), dtype=np.int64)
    pos = 0
    with torch.no_grad():
        for batch_idx in iter_batches(indices, batch_size, shuffle=False):
            x, _, _ = make_batch(images, None, batch_idx, train_aug=False)
            x = x.to(device, non_blocking=True)
            logits = model(x)
            p = logits.argmax(1).cpu().numpy()
            preds[pos:pos + len(p)] = p
            pos += len(p)
    return preds


def _eval_accuracy(model, images, labels_arr, indices, device, batch_size=512):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_idx in iter_batches(indices, batch_size, shuffle=False):
            x, y, _ = make_batch(images, labels_arr, batch_idx, train_aug=False)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total


def write_preds_csv(path, ids, preds):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred"])
        for i, p in zip(ids, preds):
            w.writerow([int(i), int(p)])


def run_training(ctx: Context, cfg: RunConfig):
    ckpt_dir, log_dir = _run_dirs(cfg.run_name)
    done_marker = os.path.join(log_dir, "DONE")
    metrics_path = os.path.join(log_dir, "metrics.csv")
    summary_path = os.path.join(log_dir, "summary.json")
    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")

    if cfg.force_restart:
        for p in (done_marker, metrics_path, summary_path, latest_ckpt):
            if os.path.exists(p):
                os.remove(p)

    if os.path.exists(done_marker) and os.path.exists(summary_path):
        print(f"[{cfg.run_name}] already DONE, loading cached summary")
        with open(summary_path, encoding="utf-8") as f:
            return json.load(f)

    set_seed(cfg.seed)
    device = ctx.device
    model = build_model(device, seed=cfg.seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                                 weight_decay=WEIGHT_DECAY, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    loss_fn = make_loss(cfg.loss_name, **cfg.loss_kwargs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    labels_arr = ctx.labels[cfg.label_source]
    noisy_arr = ctx.labels["noisy"]
    clean_arr = ctx.labels["clean"]
    n_train_total = len(ctx.train_idx)

    start_epoch = 0
    if os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        else:
            # older checkpoints have no scheduler state; the optimizer state
            # already holds the learning rate for start_epoch, so only the
            # scheduler's epoch counter needs to be put back
            scheduler.last_epoch = start_epoch
        # a different seed per resume point, so the resumed epochs don't
        # replay the shuffling order of epochs 0, 1, 2, ...
        set_seed(cfg.seed + start_epoch)
        print(f"[{cfg.run_name}] resuming from epoch {start_epoch}")

        # The checkpoint is only written after metrics.csv/caches are appended
        # for an epoch, so a crash between those writes and the checkpoint
        # save can leave trailing rows for an epoch > ck["epoch"]. Trim back
        # to a consistent state before continuing.
        if os.path.exists(metrics_path):
            with open(metrics_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            header, body = rows[0], [r for r in rows[1:] if int(r[0]) < start_epoch]
            with open(metrics_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(body)

    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "train_acc_correct", "train_acc_mislabeled",
                 "val_acc_noisy", "val_acc_clean", "epoch_seconds"])

    per_epoch_test_preds_path = os.path.join(log_dir, "test_preds_per_epoch.npy")
    per_epoch_loss_path = os.path.join(log_dir, "per_sample_loss_per_epoch.npy")
    test_preds_cache = []
    if cfg.cache_test_preds_every_epoch and os.path.exists(per_epoch_test_preds_path):
        test_preds_cache = list(np.load(per_epoch_test_preds_path))[:start_epoch]
    loss_hist_cache = []
    if cfg.track_per_sample_loss and os.path.exists(per_epoch_loss_path):
        loss_hist_cache = list(np.load(per_epoch_loss_path))[:start_epoch]

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        model.train()
        running_loss, n_batches = 0.0, 0
        per_sample_loss = np.full(n_train_total, np.nan, dtype=np.float32) if cfg.track_per_sample_loss else None
        idx_pos = {int(v): k for k, v in enumerate(ctx.train_idx)} if cfg.track_per_sample_loss else None

        for batch_idx in iter_batches(cfg.train_indices, BATCH_SIZE, shuffle=True):
            x, y, real_idx = make_batch(ctx.train_images, labels_arr, batch_idx, train_aug=True)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                if cfg.track_per_sample_loss:
                    losses = loss_fn(logits, y, reduction="none") if cfg.loss_name == "gce" \
                        else nn.functional.cross_entropy(logits, y, reduction="none")
                    loss = losses.mean()
                else:
                    loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            n_batches += 1
            if cfg.track_per_sample_loss:
                l_np = losses.detach().cpu().numpy()
                for ii, li in zip(real_idx, l_np):
                    per_sample_loss[idx_pos[int(ii)]] = li
        scheduler.step()

        train_loss = running_loss / max(n_batches, 1)
        train_acc_correct = train_acc_mislabeled = val_acc_noisy = val_acc_clean = float("nan")
        if cfg.log_dynamics:
            correct_mask = noisy_arr[ctx.train_idx] == clean_arr[ctx.train_idx]
            correct_idx = ctx.train_idx[correct_mask]
            mislabeled_idx = ctx.train_idx[~correct_mask]
            train_acc_correct = _eval_accuracy(model, ctx.train_images, noisy_arr, correct_idx, device)
            train_acc_mislabeled = _eval_accuracy(model, ctx.train_images, noisy_arr, mislabeled_idx, device) \
                if len(mislabeled_idx) else float("nan")
            val_acc_noisy = _eval_accuracy(model, ctx.train_images, noisy_arr, ctx.val_idx, device)
            val_acc_clean = _eval_accuracy(model, ctx.train_images, clean_arr, ctx.val_idx, device)

        dt = time.time() - t0
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc_correct, train_acc_mislabeled,
                                     val_acc_noisy, val_acc_clean, dt])
        print(f"[{cfg.run_name}] epoch {epoch} loss={train_loss:.4f} "
              f"val_noisy={val_acc_noisy:.4f} val_clean={val_acc_clean:.4f} ({dt:.1f}s)")

        if cfg.cache_test_preds_every_epoch:
            preds = _predict(model, ctx.test_images, np.arange(len(ctx.test_images)), device)
            test_preds_cache.append(preds)
            np.save(per_epoch_test_preds_path, np.array(test_preds_cache, dtype=np.int64))
        if cfg.track_per_sample_loss:
            loss_hist_cache.append(per_sample_loss)
            np.save(per_epoch_loss_path, np.array(loss_hist_cache, dtype=np.float32))

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch}, latest_ckpt)

    synthetic_arr = ctx.labels["synthetic"]
    final_val_acc_noisy = _eval_accuracy(model, ctx.train_images, noisy_arr, ctx.val_idx, device)
    final_val_acc_clean = _eval_accuracy(model, ctx.train_images, clean_arr, ctx.val_idx, device)
    final_val_acc_synthetic = _eval_accuracy(model, ctx.train_images, synthetic_arr, ctx.val_idx, device)
    final_test_preds = _predict(model, ctx.test_images, np.arange(len(ctx.test_images)), device)

    summary = {
        "run_name": cfg.run_name,
        "label_source": cfg.label_source,
        "epochs": cfg.epochs,
        "n_train": int(len(cfg.train_indices)),
        # Tasks 1-4 select models on noisy val acc; Task 5 selects on synthetic val acc (see rules).
        "final_val_acc_noisy": final_val_acc_noisy,
        "final_val_acc_clean": final_val_acc_clean,
        "final_val_acc_synthetic": final_val_acc_synthetic,
        "final_test_preds": final_test_preds.tolist(),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    with open(done_marker, "w", encoding="utf-8") as f:
        f.write("done\n")
    return summary
