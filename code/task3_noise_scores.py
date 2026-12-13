"""Task 3 - Find the Mislabeled Images.

Two candidate signals are computed and compared (AUROC / precision@k against
clean labels, eval-only per the rules):
  1. 5-fold cross-validated out-of-fold confidence (all 5 of the <=5 allowed
     Task3 runs): train on 4/5 of train_idx, score the held-out 1/5 with it,
     rotating so every training sample gets exactly one out-of-fold
     prediction, using 1 - softmax_prob(given noisy label) as the "likely
     mislabeled" score.
  2. A zero-extra-cost signal from the already-trained Task1 noisy-CE run:
     each sample's own training loss averaged over its last 10 epochs.

Whichever has the higher AUROC on the training set becomes t3_noise_scores.csv.

Requires task1_task2.py to have been run first (for signal 2 and for the
noise-rate estimate used by task4's filtering method).

Run:  python task3_noise_scores.py
"""
import json
import os

import numpy as np
import torch

from common import CKPT_DIR, LOG_DIR, PRED_DIR, auroc, build_model, iter_batches, make_batch, precision_at_k
from engine import RunConfig, build_context, run_training

SEED = 42
EPOCHS = 60
K_FOLDS = 5  # uses all 5 of the <=5 training runs allowed for Task3


def _oof_confidence(ctx, ckpt_run, score_indices):
    model = build_model(ctx.device)
    ck = torch.load(os.path.join(CKPT_DIR, ckpt_run, "latest.pt"), map_location=ctx.device,
                     weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    confs = np.zeros(len(score_indices), dtype=np.float32)
    pos = 0
    with torch.no_grad():
        for batch_idx in iter_batches(score_indices, 512, shuffle=False):
            x, y, _ = make_batch(ctx.train_images, ctx.labels["noisy"], batch_idx, train_aug=False)
            x, y = x.to(ctx.device), y.to(ctx.device)
            probs = torch.softmax(model(x), dim=1)
            pt = probs.gather(1, y.view(-1, 1)).squeeze(1).cpu().numpy()
            confs[pos:pos + len(pt)] = pt
            pos += len(pt)
    return confs


def cv_scores(ctx, k=K_FOLDS):
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(ctx.train_idx)
    folds = np.array_split(perm, k)

    for i in range(k):
        train_fold = np.concatenate([folds[j] for j in range(k) if j != i])
        cfg = RunConfig(run_name=f"t3_cv_fold{i}", label_source="noisy", train_indices=train_fold,
                         epochs=EPOCHS, seed=SEED + i, loss_name="ce")
        run_training(ctx, cfg)

    score_by_idx = {}
    for i in range(k):
        held_out = folds[i]
        conf = _oof_confidence(ctx, f"t3_cv_fold{i}", held_out)
        for idx, c in zip(held_out, conf):
            score_by_idx[int(idx)] = 1.0 - float(c)
    return np.array([score_by_idx[int(i)] for i in ctx.train_idx], dtype=np.float32)


def loss_trajectory_scores(ctx):
    path = os.path.join(LOG_DIR, "t1_noisy_ce", "per_sample_loss_per_epoch.npy")
    loss_hist = np.load(path)  # (epochs, n_train) aligned with ctx.train_idx order
    tail = loss_hist[-10:]
    return np.nanmean(tail, axis=0)


def main():
    ctx = build_context()
    clean = ctx.labels["clean"][ctx.train_idx]
    noisy = ctx.labels["noisy"][ctx.train_idx]
    mislabeled_mask = (noisy != clean)
    k = int(mislabeled_mask.sum())

    score_cv = cv_scores(ctx)
    score_loss = loss_trajectory_scores(ctx)

    auroc_cv = auroc(score_cv, mislabeled_mask)
    auroc_loss = auroc(score_loss, mislabeled_mask)
    p_at_k_cv = precision_at_k(score_cv, mislabeled_mask, k)
    p_at_k_loss = precision_at_k(score_loss, mislabeled_mask, k)

    print(f"CV signal ({K_FOLDS}-fold):   AUROC={auroc_cv:.4f}  precision@{k}={p_at_k_cv:.4f}")
    print(f"Loss signal: AUROC={auroc_loss:.4f}  precision@{k}={p_at_k_loss:.4f}")

    if auroc_cv >= auroc_loss:
        best_name, best_score = f"cv_{K_FOLDS}fold_oof_confidence", score_cv
    else:
        best_name, best_score = "loss_trajectory_last10epochs", score_loss

    out_path = os.path.join(PRED_DIR, "t3_noise_scores.csv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("index,score\n")
        for idx, s in zip(ctx.train_idx, best_score):
            f.write(f"{int(idx)},{float(s)}\n")

    summary = {
        "method": best_name,
        "cv_folds": K_FOLDS,
        "cv_auroc": auroc_cv, "cv_precision_at_k": p_at_k_cv,
        "loss_auroc": auroc_loss, "loss_precision_at_k": p_at_k_loss,
        "k_mislabeled": k,
        "best_score_file_scores_npy_order_matches_train_idx": True,
    }
    with open(os.path.join(LOG_DIR, "task3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # cache the winning raw score array (indexed like ctx.train_idx) and which
    # method produced it, for task4's filter method
    np.save(os.path.join(LOG_DIR, "task3_best_scores.npy"), best_score)
    with open(os.path.join(LOG_DIR, "task3_best_method.json"), "w", encoding="utf-8") as f:
        json.dump({"method": best_name}, f)
    print("Task3 summary:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
