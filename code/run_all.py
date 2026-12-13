"""Runs Task1->Task5 in order (each step is idempotent: already-finished runs
are loaded from checkpoints/logs instead of retrained), then assembles
results.json and the predictions/ folder.

Run:  python run_all.py
"""
import task1_task2
import task3_noise_scores
import task4_robust
import task5_synthetic
import assemble_results


def main():
    task1_task2.main()
    task3_noise_scores.main()
    task4_robust.main()
    task5_synthetic.main()
    assemble_results.main()


if __name__ == "__main__":
    main()
