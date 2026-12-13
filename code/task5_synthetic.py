"""Task 5 - Real vs Synthetic Noise.

Retrain on the synthetic_label column (symmetric noise, same overall rate as
the human labels) using:
  1. The Task1 CE baseline recipe -> t5_baseline_synth.csv
  2. Whichever Task4 method won ("best_method") -> t5_best_synth.csv

If the winning Task4 method is "filter", a fresh filter mask is derived from
the synthetic baseline run's own per-sample training loss (tracked at zero
extra training cost on run #1 below) rather than reusing the noisy-label
Task3 scores, since those scores are specific to the noisy_label column.

Requires task1_task2.py and task4_robust.py to have been run first.

Run:  python task5_synthetic.py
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

    with open(os.path.join(LOG_DIR, "task4_summary.json"), encoding="utf-8") as f:
        task4_summary = json.load(f)
    best_method = task4_summary["best_method"]

    # --- baseline: Task1 CE recipe on synthetic labels. Track per-sample loss
    # in case the "filter" method needs it below (zero extra cost either way).
    base_cfg = RunConfig(run_name="t5_baseline_synth", label_source="synthetic", train_indices=ctx.train_idx,
                          epochs=EPOCHS, seed=SEED, loss_name="ce", track_per_sample_loss=True)
    base_result = run_training(ctx, base_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t5_baseline_synth.csv"), range(len(ctx.test_images)),
                     base_result["final_test_preds"])

    # run_name is tagged with the method (not just "t5_best_synth") so that if
    # task4_summary.json's best_method ever changes between pipeline runs,
    # engine.run_training's DONE-cache can't silently return a stale result
    # trained under the *previous* winning method's config.
    run_name = f"t5_best_synth_{best_method}"
    if best_method == "gce":
        best_cfg = RunConfig(run_name=run_name, label_source="synthetic", train_indices=ctx.train_idx,
                              epochs=EPOCHS, seed=SEED, loss_name="gce", loss_kwargs={"q": 0.7})
    elif best_method == "label_smooth":
        best_cfg = RunConfig(run_name=run_name, label_source="synthetic", train_indices=ctx.train_idx,
                              epochs=EPOCHS, seed=SEED, loss_name="ce", loss_kwargs={"smoothing": 0.1})
    else:  # filter
        loss_hist = np.load(os.path.join(LOG_DIR, "t5_baseline_synth", "per_sample_loss_per_epoch.npy"))
        scores = np.nanmean(loss_hist[-10:], axis=0)  # aligned with ctx.train_idx order
        keep_frac = 1.0 - noise_rate
        n_keep = int(round(keep_frac * len(ctx.train_idx)))
        order = np.argsort(scores)
        filtered_indices = ctx.train_idx[order[:n_keep]]
        best_cfg = RunConfig(run_name=run_name, label_source="synthetic", train_indices=filtered_indices,
                              epochs=EPOCHS, seed=SEED, loss_name="ce")

    best_result = run_training(ctx, best_cfg)
    write_preds_csv(os.path.join(PRED_DIR, "t5_best_synth.csv"), range(len(ctx.test_images)),
                     best_result["final_test_preds"])

    summary = {
        "best_method_ported": best_method,
        "val_acc_synthetic_labels__baseline": base_result["final_val_acc_synthetic"],
        "val_acc_synthetic_labels__best_method": best_result["final_val_acc_synthetic"],
    }
    with open(os.path.join(LOG_DIR, "task5_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Task5 summary:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
