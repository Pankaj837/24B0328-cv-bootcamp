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
| 2 | Early stopping at the best noisy-validation epoch (41, just before memorisation starts at 43) | 0.553 |
| 3 | Finding wrong labels from per-sample loss over the last 10 epochs | AUROC 0.903 |
| 4 | Robust training: GCE (q = 0.7) and filter-then-retrain tie, label smoothing lower | 0.563 |
| 5 | Same comparison with synthetic symmetric noise: CE vs GCE | 0.447 vs 0.529 |

Each number is one run with one seed, and the early-stopping epoch was picked on the same validation labels, so small
differences between methods should not be over-read.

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
