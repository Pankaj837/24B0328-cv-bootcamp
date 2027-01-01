# Learning from noisy human labels (CIFAR-10N)

My submission for the Computer Vision bootcamp of Inter-IIT Tech Meet 15.0. The task: train a ResNet-18 from
scratch on CIFAR-10 images whose training labels come from human annotators (CIFAR-10N "worst" labels, about
40% wrong), then find the mislabeled images and train models that stay accurate despite them.

Rules followed: the given ResNet-18 only, no pretrained weights or external data, at most 60 epochs and two
networks per method, and model choice made on noisy validation labels. The clean labels did pick the Task 3
noise score and set how many images the Task 4 filter drops, so the filter result used clean-label information;
GCE, the method reported as best, did not (see `code/README.md`).

## Results (validation set, noisy labels unless stated)

| Task | What | Result |
|---|---|---|
| 1 | Noise rate of the training labels | 40.2% |
| 1 | Plain cross-entropy on noisy labels / on clean labels (reference) | 0.505 / 0.587 |
| 2 | Early stopping at the best noisy-validation epoch (41; memorisation starts around epochs 38 to 47, see below) | 0.553 |
| 3 | Finding wrong labels from per-sample loss over the last 10 epochs | AUROC 0.903 |
| 4 | Robust training: GCE (q = 0.7) and filter-then-retrain tie, label smoothing lower; early stopping (Task 2) gets 0.553 | 0.563 |
| 5 | Same comparison with synthetic symmetric noise: CE vs GCE | 0.447 vs 0.529 |

Each number is one run with one seed, and the early-stopping epoch was picked on the same validation labels, so small
differences between methods should not be over-read. Runs are also not bit-for-bit repeatable (cuDNN autotuning and
mixed precision), so the exact GCE/filter tie would not recur on a rerun.

**What a later review changed in the reading of these numbers:**
- *Early stopping is the baseline to beat, not final-epoch CE.* Plain CE stopped at its best epoch gets 0.553 on noisy and
  0.797 on clean validation labels. GCE gets 0.563 and 0.803: about the same, within one seed's noise. Only filtering
  (0.818 on clean labels, with clean-label help) is clearly better.
- *The memorisation epoch depends on a setting chosen by hand.* The detector's slope threshold (0.01 per epoch) gives
  epoch 43; 0.005 gives 38, 0.015 gives 45 and 0.02 gives 47. Accuracy on the mislabelled training images is already
  rising before 43 (0.144 at epoch 30, 0.201 at 39), so the early-stop epoch (41) is around the start of memorisation,
  not clearly before it.
- *Task 5's two accuracies are not on the same scale* (see report.md, Q5).

`report.md` answers the five questions in the brief. `results.json` holds the Task 1, 2, 4 and 5 numbers above. Other numbers
in `report.md`, such as the Task 1 confusion counts, the Task 3 AUROC and precision (and the 2-fold vs 5-fold comparison)
and the Task 4 accuracies on clean labels, were read from the training runs' output (`logs/` and the console, not
committed), so they cannot be checked from this repository.

## Layout

```
model.py       the ResNet-18 every team had to use (given by the organisers)
code/          training and analysis scripts (run_all.py runs tasks 1-5 in order)
tests/         losses, batching and metrics, and checks that the saved predictions match results.json (`pytest`)
predictions/   per-image predictions and noise scores for every task
results.json   the main metrics (see above)
report.md      written answers
```

`code/README.md` explains the environment and how to reproduce each task.

The data (CIFAR-10 images with the CIFAR-10N human labels, as `.npy` arrays plus `labels.csv`) came with the
bootcamp kit and is not included; place it in `data/` at the repository root.
