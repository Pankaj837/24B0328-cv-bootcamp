"""Task 4 - Robust Training.

Three methods (the full 1-3 allowed), same budget as the Task1 noisy baseline:
  1. Generalized Cross Entropy (GCE) robust loss, trained directly on noisy labels.
  2. Filter-then-retrain: drop the most-suspicious fraction of training samples
     using the Task3 noise scores (fraction = the Task1-measured noise rate),
     then train plain CE on the remaining (cleaner) subset.
  3. Label smoothing (smoothing=0.1), trained directly on noisy labels.

"best" = whichever has the higher final noisy validation accuracy (per the rules).

Requires task1_task2.py and task3_noise_scores.py to have been run first.

Run:  python task4_robust.py
"""
import json
import os

import numpy as np

from common import LOG_DIR, PRED_DIR
from engine import RunConfig, build_context, run_training, write_preds_csv

EPOCHS = 60
SEED = 0


def main():
    ctx = build_context()

    with open(os.path.join(LOG_DIR, "task1_task2_summary.json"), encoding="utf-8") as f:
        task1_summary = json.load(f)["task1"]
    noise_rate = task1_summary["noise_rate"]

    scores = np.load(os.path.join(LOG_DIR, "task3_best_scores.npy"))  # aligned with ctx.train_idx
    with open(os.path.join(LOG_DIR, "task3_best_method.json"), encoding="utf-8") as f:
        task3_method = json.load(f)["method"]

    # --- method 1: GCE robust loss
    gce_cfg = RunConfig(run_name="t4_gce", label_source="noisy", train_indices=ctx.train_idx,
                         epochs=EPOCHS, seed=SEED, loss_name="gce", loss_kwargs={"q": 0.7})
    gce_result = run_training(ctx, gce_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t4_gce.csv"), range(len(ctx.test_images)),
                     gce_result["final_test_preds"])

    # --- method 2: filter by Task3 score, then retrain CE
    keep_frac = 1.0 - noise_rate
    n_keep = int(round(keep_frac * len(ctx.train_idx)))
    order = np.argsort(scores)  # ascending: lowest suspicion first
    keep_positions = order[:n_keep]
    filtered_indices = ctx.train_idx[keep_positions]

    # run_name tagged with the Task3 method so a different winning signal
    # (e.g. after re-running Task3 with more CV folds) can't collide with a
    # stale DONE-cache entry trained on a different filter mask.
    filter_run_name = f"t4_filter_{task3_method}"
    filter_cfg = RunConfig(run_name=filter_run_name, label_source="noisy", train_indices=filtered_indices,
                            epochs=EPOCHS, seed=SEED, loss_name="ce")
    filter_result = run_training(ctx, filter_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t4_filter.csv"), range(len(ctx.test_images)),
                     filter_result["final_test_preds"])

    # --- method 3: label smoothing
    ls_cfg = RunConfig(run_name="t4_label_smooth", label_source="noisy", train_indices=ctx.train_idx,
                        epochs=EPOCHS, seed=SEED, loss_name="ce", loss_kwargs={"smoothing": 0.1})
    ls_result = run_training(ctx, ls_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t4_label_smooth.csv"), range(len(ctx.test_images)),
                     ls_result["final_test_preds"])

    methods = {
        "gce": {"file": "t4_gce.csv", "val_acc_noisy_labels": gce_result["final_val_acc_noisy"]},
        "filter": {"file": "t4_filter.csv", "val_acc_noisy_labels": filter_result["final_val_acc_noisy"],
                   "n_kept": int(n_keep), "n_dropped": int(len(ctx.train_idx) - n_keep)},
        "label_smooth": {"file": "t4_label_smooth.csv", "val_acc_noisy_labels": ls_result["final_val_acc_noisy"]},
    }
    best_method = max(methods, key=lambda m: methods[m]["val_acc_noisy_labels"])

    summary = {"methods": methods, "best_method": best_method}
    with open(os.path.join(LOG_DIR, "task4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Task4 summary:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
