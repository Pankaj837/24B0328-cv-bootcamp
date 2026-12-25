# Reproducing this submission

## Environment

A Python 3.13 virtual environment is required (the system default Python was
too new for PyTorch wheels at submission time). From the project root:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install numpy scikit-learn
```

(`cu128` targets an NVIDIA GPU with a CUDA 12.8-compatible driver; use a CPU
or a different `cuXXX` wheel index if that doesn't match your machine.)

All commands below are run from the `code/` directory using
`..\.venv\Scripts\python.exe` (or activate the venv first).

## Reproduce everything

```
cd code
..\.venv\Scripts\python.exe run_all.py
```

This runs Task 1 through Task 5 in order and then assembles `results.json`.
Every step is idempotent: a step that already finished (its
`logs/<run_name>/DONE` marker exists) is loaded from cache instead of
re-trained, so the script can be safely re-run after an interruption.

## Reproduce a single task

```
..\.venv\Scripts\python.exe task1_task2.py       # Task 1 (baselines + confusion matrix) and Task 2 (dynamics/early-stop)
..\.venv\Scripts\python.exe task3_noise_scores.py  # Task 3 (noise scores), requires task1_task2.py first
..\.venv\Scripts\python.exe task4_robust.py        # Task 4 (robust training), requires task1_task2.py + task3_noise_scores.py first
..\.venv\Scripts\python.exe task5_synthetic.py     # Task 5 (synthetic-noise comparison), requires task1_task2.py + task4_robust.py first
..\.venv\Scripts\python.exe assemble_results.py    # writes results.json from the logs/ summaries above
```

## What each script produces

| Script | Writes |
|---|---|
| `task1_task2.py` | `predictions/t1_clean_ref.csv`, `predictions/t1_noisy_ce.csv`, `predictions/t2_dynamics.csv`, `predictions/t2_early_stop.csv`, `logs/task1_task2_summary.json` |
| `task3_noise_scores.py` | `predictions/t3_noise_scores.csv`, `logs/task3_summary.json` |
| `task4_robust.py` | `predictions/t4_gce.csv`, `predictions/t4_filter.csv`, `predictions/t4_label_smooth.csv`, `logs/task4_summary.json` |
| `task5_synthetic.py` | `predictions/t5_baseline_synth.csv`, `predictions/t5_best_synth.csv`, `logs/task5_summary.json` |
| `assemble_results.py` | `results.json` (project root) |

`results.json`'s `name` and `roll_no` fields are set by the `NAME`/`ROLL_NO`
constants at the top of `assemble_results.py`.

## Code layout

- `model.py` (project root, provided, unmodified) — the required ResNet-18.
- `common.py` — data loading, `ArrayDataset` (in-memory CIFAR-style
  augmentation: random crop pad-4 + horizontal flip), loss functions
  (CE / label-smoothed CE / Generalized Cross Entropy), AUROC / precision@k.
- `engine.py` — the shared, resumable training loop (`run_training`): fixed
  optimizer/schedule/augmentation across every run (SGD momentum+nesterov,
  weight_decay 5e-4, cosine LR, batch 128), per-epoch checkpointing, optional
  per-epoch dynamics logging and per-epoch test-prediction/per-sample-loss
  caching (used by Task 2 and Task 3 respectively).
- `task1_task2.py`, `task3_noise_scores.py`, `task4_robust.py`,
  `task5_synthetic.py` — one script per task (Task 2 is folded into Task 1's
  script since it reuses that run).
- `run_all.py` — runs all of the above in dependency order.
- `assemble_results.py` — fills `results.json` from the per-task summaries.

## Training-run budget used

1. `t1_clean_ref` (60 epochs, clean labels)
2. `t1_noisy_ce` (60 epochs, noisy labels) — also the source of Task 2's
   dynamics and Task 3's free loss-trajectory signal
3. `t3_cv_fold0` .. `t3_cv_fold4` (60 epochs each, trained on 4/5 of
   train_idx, held out 1/5 for out-of-fold scoring) — Task 3's 5-fold
   cross-validated out-of-fold confidence signal, using the full ≤5 runs
   allowed for Task 3
4. `t4_gce` (60 epochs, GCE robust loss on noisy labels)
5. `t4_filter_<task3 method>` (60 epochs, CE on the Task-3-filtered subset of
   noisy labels; the run-name is tagged with whichever Task3 signal won, so a
   re-run after Task 3's winning signal changes can't silently return a stale
   cached result trained on a different filter mask)
6. `t4_label_smooth` (60 epochs, label-smoothed CE on noisy labels) — the 3rd
   (of up to 3) allowed Task 4 method
7. `t5_baseline_synth` (60 epochs, CE on synthetic labels)
8. `t5_best_synth_<method>` (60 epochs, the Task 4 winner's recipe on
   synthetic labels; the run-name is tagged with the winning method's name so
   a re-run after `task4_summary.json`'s `best_method` changes can't silently
   return a stale cached result trained under a different method's config)

12 full ResNet-18 training runs total, each ≤60 epochs, each using ≤2
networks (Task 3 uses all 5 of its ≤5 allowed runs; Task 4 uses all 3 of its
≤3 allowed methods, each 1 network).

## Noise-score method (Task 3)

Two candidate per-sample scores are computed and compared by AUROC /
precision@k against `clean_label`, and the one with the higher AUROC is kept,
so this choice uses the clean labels:

- **5-fold cross-validated out-of-fold confidence**: `1 - softmax_prob(given
  noisy label)`, scored by a model that never saw that sample during
  training (every training sample gets exactly one out-of-fold score, from
  the one fold that held it out).
- **Loss-trajectory**: each sample's own training loss in the `t1_noisy_ce`
  run, averaged over its last 10 epochs — a free signal, no extra training.

Whichever wins is written to `predictions/t3_noise_scores.csv` and recorded
in `logs/task3_summary.json` and `results.json`'s `task3.method`.

Apart from the Task 1 clean-label reference run, clean labels are used in two
more places. Task 4's filter drops as many samples as the Task 1 noise rate
says are mislabeled (18,109 of 45,000), and that rate is measured against
`clean_label`. Task 5's filter branch would reuse the same rate, but it did
not run because GCE won Task 4. So the filter method's result (0.5632
noisy-val accuracy) used clean-label information; GCE, the method reported as
best, did not. The choice between Task 4 methods was made on noisy validation
accuracy.
