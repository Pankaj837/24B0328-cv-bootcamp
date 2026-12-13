"""Fills results.json (at project root) from the per-task summary jsons in logs/.

'name' and 'roll_no' are set via the NAME/ROLL_NO constants below.

Run:  python assemble_results.py
"""
import json
import os

import torch

from common import LOG_DIR, ROOT
from engine import BATCH_SIZE

SEED = 0
NAME = "24b0328@iitb.ac.in"
ROLL_NO = "24b0328"


def _load(name):
    with open(os.path.join(LOG_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    t12 = _load("task1_task2_summary.json")
    t3 = _load("task3_summary.json")
    t4 = _load("task4_summary.json")
    t5 = _load("task5_summary.json")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    results = {
        "name": NAME,
        "roll_no": ROLL_NO,
        "seed": SEED,
        "training_setup": {
            "optimizer": "SGD(momentum=0.9, nesterov=True, weight_decay=5e-4)",
            "learning_rate_schedule": "cosine annealing, base lr 0.1, T_max=epochs",
            "batch_size": BATCH_SIZE,
            "epochs": 60,
            "augmentation": "random crop (pad 4, 32x32) + random horizontal flip",
            "gpu_used": gpu_name,
        },
        "task1": {
            "noise_rate": t12["task1"]["noise_rate"],
            "val_acc_noisy_labels__clean_ref_model": t12["task1"]["val_acc_noisy_labels__clean_ref_model"],
            "val_acc_noisy_labels__noisy_ce_model": t12["task1"]["val_acc_noisy_labels__noisy_ce_model"],
        },
        "task2": {
            "memorization_start_epoch": t12["task2"]["memorization_start_epoch"],
            "early_stop_epoch": t12["task2"]["early_stop_epoch"],
            "val_acc_noisy_labels_at_early_stop": t12["task2"]["val_acc_noisy_at_early_stop"],
        },
        "task3": {"method": t3["method"]},
        "task4": {
            "methods": [
                {"name": name, "file": info["file"], "val_acc_noisy_labels": info["val_acc_noisy_labels"]}
                for name, info in t4["methods"].items()
            ],
            "best_method": t4["best_method"],
        },
        "task5": {
            "val_acc_synthetic_labels__baseline": t5["val_acc_synthetic_labels__baseline"],
            "val_acc_synthetic_labels__best_method": t5["val_acc_synthetic_labels__best_method"],
        },
    }

    out_path = os.path.join(ROOT, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
