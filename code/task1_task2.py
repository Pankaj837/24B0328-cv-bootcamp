"""Task 1 (Data & Baselines) and Task 2 (Training Dynamics).

Task 2 reuses the Task 1 noisy-CE run (same training run), so they are
combined here: that run logs per-epoch dynamics and caches per-epoch test
predictions, which both the Task1 final-epoch submission and the Task2
early-stop submission are extracted from.

Run:  python task1_task2.py
"""
import csv
import json
import os

import numpy as np

from common import LOG_DIR, NUM_CLASSES, PRED_DIR, load_classes, load_idx_file, load_labels
from engine import RunConfig, build_context, run_training, write_preds_csv

RUN_NOISY = "t1_noisy_ce"
RUN_CLEAN = "t1_clean_ref"
EPOCHS = 60
SEED = 0


def compute_confusion_and_noise_rate():
    labels = load_labels()
    train_idx = load_idx_file("train_idx.txt")
    classes = load_classes()
    noisy = labels["noisy"][train_idx]
    clean = labels["clean"][train_idx]

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)  # rows=clean, cols=noisy
    for c, n in zip(clean, noisy):
        cm[c, n] += 1
    noise_rate = float((noisy != clean).mean())

    log_dir = os.path.join(LOG_DIR, "task1")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "confusion_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clean\\noisy"] + classes)
        for i, row in enumerate(cm):
            w.writerow([classes[i]] + row.tolist())

    # top off-diagonal confused pairs (clean -> noisy), excluding the diagonal
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], classes[i], classes[j]))
    pairs.sort(reverse=True)
    top_pairs = pairs[:10]

    summary = {"noise_rate": noise_rate, "n_train": int(len(train_idx)),
               "n_mislabeled": int((noisy != clean).sum()),
               "top_confused_pairs": [{"clean": c, "noisy": n, "count": int(cnt)} for cnt, c, n in top_pairs]}
    with open(os.path.join(log_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Task1 noise_rate:", noise_rate)
    print("Top confused (clean -> noisy) pairs:")
    for cnt, c, n in top_pairs[:10]:
        print(f"  {c:>10s} -> {n:<10s} : {cnt}")
    return summary


def identify_memorization_epoch(metrics_rows, slope_thresh=0.01, sustain_epochs=5, warmup=5):
    """Memorization is defined as the onset of a *sustained* positive slope in
    train_acc_mislabeled (the model starting to fit wrong labels), not just an
    absolute level — early-training noise can jiggle the raw curve well
    before any real memorization. We smooth with a 3-epoch moving average,
    take its discrete derivative, and return the first epoch (after a short
    warmup) whose smoothed slope and the following `sustain_epochs` epochs'
    slopes all stay above `slope_thresh` (absolute accuracy gain per epoch).
    """
    mis = np.array([r["train_acc_mislabeled"] for r in metrics_rows])
    if np.all(np.isnan(mis)):
        return None
    n = len(mis)
    smoothed = np.array([np.nanmean(mis[max(0, i - 1):i + 2]) for i in range(n)])
    slope = np.diff(smoothed)  # slope[i] = smoothed[i+1] - smoothed[i]
    for i in range(warmup, len(slope) - sustain_epochs):
        window = slope[i:i + sustain_epochs]
        if np.all(window[~np.isnan(window)] >= slope_thresh):
            return i + 1  # epoch index where the sustained rise begins
    # fallback: epoch of steepest single-epoch rise
    diffs = np.diff(mis)
    return int(np.nanargmax(diffs)) + 1


def read_metrics(run_name):
    path = os.path.join(LOG_DIR, run_name, "metrics.csv")
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({k: (float(v) if v not in ("", "nan") else float("nan")) for k, v in row.items()})
    return rows


def main():
    task1_summary = compute_confusion_and_noise_rate()

    ctx = build_context()

    clean_cfg = RunConfig(run_name=RUN_CLEAN, label_source="clean", train_indices=ctx.train_idx,
                           epochs=EPOCHS, seed=SEED, loss_name="ce")
    clean_result = run_training(ctx, clean_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t1_clean_ref.csv"),
                     range(len(ctx.test_images)), clean_result["final_test_preds"])

    noisy_cfg = RunConfig(run_name=RUN_NOISY, label_source="noisy", train_indices=ctx.train_idx,
                           epochs=EPOCHS, seed=SEED, loss_name="ce",
                           log_dynamics=True, track_per_sample_loss=True,
                           cache_test_preds_every_epoch=True)
    noisy_result = run_training(ctx, noisy_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t1_noisy_ce.csv"),
                     range(len(ctx.test_images)), noisy_result["final_test_preds"])

    # ---- Task 2: dynamics + early stop, from the noisy_ce run's logs
    metrics_rows = read_metrics(RUN_NOISY)
    dyn_path = os.path.join(PRED_DIR, "t2_dynamics.csv")
    with open(dyn_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_acc_correct", "train_acc_mislabeled", "val_acc_noisy", "val_acc_clean"])
        for r in metrics_rows:
            w.writerow([int(r["epoch"]), r["train_acc_correct"], r["train_acc_mislabeled"],
                        r["val_acc_noisy"], r["val_acc_clean"]])

    mem_epoch = identify_memorization_epoch(metrics_rows)
    val_noisy_curve = np.array([r["val_acc_noisy"] for r in metrics_rows])
    early_stop_epoch = int(np.nanargmax(val_noisy_curve))

    test_preds_per_epoch = np.load(os.path.join(LOG_DIR, RUN_NOISY, "test_preds_per_epoch.npy"))
    early_stop_preds = test_preds_per_epoch[early_stop_epoch]
    write_preds_csv(os.path.join(PRED_DIR, "t2_early_stop.csv"), range(len(ctx.test_images)), early_stop_preds)

    task2_summary = {
        "memorization_start_epoch": mem_epoch,
        "early_stop_epoch": early_stop_epoch,
        "val_acc_noisy_at_early_stop": float(val_noisy_curve[early_stop_epoch]),
        "val_acc_clean_at_early_stop": float(metrics_rows[early_stop_epoch]["val_acc_clean"]),
        "val_acc_noisy_final_epoch": float(val_noisy_curve[-1]),
    }
    with open(os.path.join(LOG_DIR, "task2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(task2_summary, f, indent=2)

    full_summary = {
        "task1": {**task1_summary,
                  "val_acc_noisy_labels__clean_ref_model": clean_result["final_val_acc_noisy"],
                  "val_acc_noisy_labels__noisy_ce_model": noisy_result["final_val_acc_noisy"]},
        "task2": task2_summary,
    }
    with open(os.path.join(LOG_DIR, "task1_task2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print("Task2 summary:", json.dumps(task2_summary, indent=2))
    return full_summary


if __name__ == "__main__":
    main()
