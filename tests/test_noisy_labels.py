"""Losses, batching and metrics, and consistency of the committed predictions with results.json. Needs no data or GPU."""
import csv
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "predictions")
sys.path.insert(0, os.path.join(ROOT, "code"))

import common  # noqa: E402
import engine  # noqa: E402
from task1_task2 import identify_memorization_epoch  # noqa: E402


def _results():
    with open(os.path.join(ROOT, "results.json"), encoding="utf-8") as f:
        return json.load(f)


def _rows(name):
    with open(os.path.join(PRED, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- losses and metrics
def test_gce_lies_between_cross_entropy_and_absolute_error():
    logits, y = torch.randn(64, 10, generator=torch.Generator().manual_seed(0)), torch.arange(64) % 10
    p = F.softmax(logits, 1)[torch.arange(64), y]
    assert common.GCELoss(1.0)(logits, y).item() == pytest.approx((1 - p).mean().item(), abs=1e-6)
    ce = F.cross_entropy(logits.double(), y).item()
    assert common.GCELoss(1e-4)(logits.double(), y).item() == pytest.approx(ce, rel=1e-3)


def test_gce_gives_a_confidently_wrong_label_almost_no_gradient():
    def grad(loss):
        logits = torch.tensor([[12.0, 0.0, 0.0]], requires_grad=True)
        loss(logits, torch.tensor([1])).backward()
        return logits.grad.abs().max().item()
    assert grad(common.GCELoss(0.7)) < 0.01 and grad(common.make_loss("ce")) > 0.9


def test_ranking_metrics_by_hand():
    scores, wrong = np.array([0.9, 0.1, 0.8, 0.3]), np.array([True, False, False, True])
    assert common.auroc(scores, wrong) == pytest.approx(0.75)
    assert common.precision_at_k(scores, wrong, 2) == 0.5


# ---------------------------------------------------------------- batches
def test_batches_cover_every_sample_once():
    idx = np.arange(100, 400)
    for shuffle in (False, True):
        out = np.concatenate(list(common.iter_batches(idx, 128, shuffle)))
        assert sorted(out) == list(idx) and (list(out) == list(idx)) != shuffle


def test_images_are_normalised_and_labels_stay_aligned():
    images = np.random.RandomState(0).randint(0, 256, (20, 32, 32, 3), dtype=np.uint8)
    x, y, _ = common.make_batch(images, np.arange(20), [7, 3])
    expected = (images[3] / 255.0 - common.CIFAR_MEAN) / common.CIFAR_STD
    assert np.allclose(x[1].permute(1, 2, 0).numpy(), expected, atol=1e-5) and y.tolist() == [7, 3]


def test_augmentation_crops_and_flips_the_same_image():
    ramp = np.arange(32, dtype=np.uint8)[None, None, :, None].repeat(32, 1).repeat(3, 3) * 4     # brightness grows to the right
    common.set_seed(0)
    x, _, _ = common.make_batch(np.repeat(ramp, 64, 0), None, np.arange(64), train_aug=True)
    slope = (x[:, 0, 16, 20] - x[:, 0, 16, 12]).sign()
    assert x.shape == (64, 3, 32, 32) and 10 < int((slope > 0).sum()) < 54           # some flipped, some not
    assert (x.abs() < 10).all()


def test_the_network_maps_a_batch_to_ten_classes():
    assert common.build_model(torch.device("cpu"), seed=0)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_a_tiny_run_finishes_and_is_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CKPT_DIR", str(tmp_path / "ck"))
    monkeypatch.setattr(engine, "LOG_DIR", str(tmp_path / "log"))
    monkeypatch.setattr(engine, "build_model", lambda device, seed=None: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)))
    rng = np.random.RandomState(0)
    y = rng.randint(0, 10, 40)
    ctx = engine.Context(rng.randint(0, 256, (40, 32, 32, 3), dtype=np.uint8), rng.randint(0, 256, (5, 32, 32, 3), dtype=np.uint8),
                         {"clean": y, "noisy": np.roll(y, 1), "synthetic": y}, np.arange(30), np.arange(30, 40), list("abcdefghij"),
                         torch.device("cpu"))
    cfg = engine.RunConfig("t", "noisy", ctx.train_idx, epochs=2, log_dynamics=True, track_per_sample_loss=True)
    first = engine.run_training(ctx, cfg)
    losses = np.load(tmp_path / "log" / "t" / "per_sample_loss_per_epoch.npy")
    assert losses.shape == (2, 30) and np.isfinite(losses).all()
    assert len(first["final_test_preds"]) == 5 and engine.run_training(ctx, cfg) == first


@pytest.mark.parametrize("old_checkpoint", [False, True])
def test_a_resumed_run_keeps_the_learning_rate_schedule(tmp_path, monkeypatch, old_checkpoint):
    monkeypatch.setattr(engine, "CKPT_DIR", str(tmp_path / "ck"))
    monkeypatch.setattr(engine, "LOG_DIR", str(tmp_path / "log"))
    monkeypatch.setattr(engine, "build_model", lambda device, seed=None: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)))
    rng = np.random.RandomState(0)
    y = rng.randint(0, 10, 40)
    ctx = engine.Context(rng.randint(0, 256, (40, 32, 32, 3), dtype=np.uint8), rng.randint(0, 256, (5, 32, 32, 3), dtype=np.uint8),
                         {"clean": y, "noisy": y, "synthetic": y}, np.arange(30), np.arange(30, 40), list("abcdefghij"),
                         torch.device("cpu"))

    orders, lrs, real_batches, real_save = [], {}, engine.iter_batches, torch.save

    def batches(indices, batch_size, shuffle=False):
        out = list(real_batches(indices, batch_size, shuffle=shuffle))
        if shuffle:
            orders.append(np.concatenate(out))
        yield from out

    class Crash(Exception):
        pass

    def save(obj, path):
        run = os.path.basename(os.path.dirname(path))
        if old_checkpoint:
            obj.pop("scheduler", None)  # checkpoints written before the scheduler was saved
        lrs.setdefault(run, []).append(obj["optimizer"]["param_groups"][0]["lr"])
        real_save(obj, path)
        if run == "resumed" and obj["epoch"] == 2:
            raise Crash

    monkeypatch.setattr(engine, "iter_batches", batches)
    monkeypatch.setattr(torch, "save", save)
    engine.run_training(ctx, engine.RunConfig("full", "noisy", ctx.train_idx, epochs=6))
    with pytest.raises(Crash):
        engine.run_training(ctx, engine.RunConfig("resumed", "noisy", ctx.train_idx, epochs=6))
    engine.run_training(ctx, engine.RunConfig("resumed", "noisy", ctx.train_idx, epochs=6))
    assert lrs["resumed"] == lrs["full"]
    assert not np.array_equal(orders[9], orders[6])  # epoch 3 after the resume does not replay epoch 0's order


# ---------------------------------------------------------------- committed results
def test_task2_results_follow_from_the_saved_curves():
    rows = [{k: float(v) for k, v in r.items()} for r in _rows("t2_dynamics.csv")]
    noisy = [r["val_acc_noisy"] for r in rows]
    task2, task1 = _results()["task2"], _results()["task1"]
    assert len(rows) == 60
    assert int(np.argmax(noisy)) == task2["early_stop_epoch"]
    assert max(noisy) == pytest.approx(task2["val_acc_noisy_labels_at_early_stop"])
    assert noisy[-1] == pytest.approx(task1["val_acc_noisy_labels__noisy_ce_model"])
    assert identify_memorization_epoch(rows) == task2["memorization_start_epoch"]


@pytest.mark.parametrize("name", sorted(f for f in os.listdir(PRED) if f not in ("t2_dynamics.csv", "t3_noise_scores.csv")))
def test_prediction_files_are_complete(name):
    rows = _rows(name)
    assert [int(r["id"]) for r in rows] == list(range(10000)) and {int(r["pred"]) for r in rows} == set(range(10))


def test_noise_scores_cover_the_training_set():
    rows = _rows("t3_noise_scores.csv")
    assert len({int(r["index"]) for r in rows}) == 45000 and all(math.isfinite(float(r["score"])) for r in rows)


def test_the_best_method_is_the_highest_score():
    task4 = _results()["task4"]
    scores = {m["name"]: m["val_acc_noisy_labels"] for m in task4["methods"]}
    assert scores[task4["best_method"]] == max(scores.values())


# ---------------------------------------------------------------- added in the round 8 review
def test_precision_at_k_takes_the_highest_scores():
    scores, wrong = np.array([0.9, 0.8, 0.1, 0.2]), np.array([True, True, False, False])
    assert common.precision_at_k(scores, wrong, 2) == 1.0      # ascending order would give 0


def test_the_filter_keeps_the_least_suspicious_samples():
    scores = np.array([0.7, 0.1, 0.9, 0.3, 0.5])
    assert sorted(common.least_suspicious(scores, 3).tolist()) == [1, 3, 4]


def test_memorisation_is_the_start_of_a_sustained_rise():
    flat, rise = [0.15] * 20, [0.15 + 0.03 * i for i in range(1, 15)]
    rows = [{"train_acc_mislabeled": v} for v in flat + rise]
    assert identify_memorization_epoch(rows) in (19, 20)
    assert identify_memorization_epoch(rows, slope_thresh=0.05) != identify_memorization_epoch(rows)


def test_the_readme_gives_the_memorisation_range_the_detector_finds():
    rows = [{k: float(v) for k, v in r.items()} for r in _rows("t2_dynamics.csv")]
    found = [identify_memorization_epoch(rows, slope_thresh=t) for t in (0.005, 0.01, 0.015, 0.02)]
    assert found == [38, 43, 45, 47]
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert "epochs 38 to 47" in text


def test_early_stopped_cross_entropy_is_in_the_comparison():
    rows = [{k: float(v) for k, v in r.items()} for r in _rows("t2_dynamics.csv")]
    best = max(rows, key=lambda r: r["val_acc_noisy"])
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert f"{best['val_acc_noisy']:.3f} on noisy and\n  {best['val_acc_clean']:.3f}" in text
