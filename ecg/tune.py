"""CNN tuning on the validation patients only. DS2 is never touched here.

Usage: python -m ecg.tune [stage]   (writes results/tuning_<stage>.csv)
"""
import sys
import time

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from ecg.data import CLASSES, RESULTS, build_beats
from ecg.run import LABELS, make_splits, predict, train_cnn

SEEDS = [0, 1, 2]

STAGES = {
    # One change at a time against the v0.1.0 baseline.
    "1": {
        "baseline": {},
        "long+cosine": {"epochs": 40, "cosine": True},
        "sqrt weights": {"weight_power": 0.5},
        "beat norm": {"beat_norm": True},
        "augment": {"augment": True},
    },
}


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "1"
    beats = build_beats()
    train, val, _ = make_splits(beats)["inter"]
    labels = beats["labels"]

    rows = []
    for model_name, use_rr in [("CNN", False), ("CNN+RR", True)]:
        for config_name, config in STAGES[stage].items():
            for seed in SEEDS:
                started = time.time()
                model, waves, rr, best_f1 = train_cnn(
                    beats, train, val, use_rr, {**config, "seed": seed, "verbose": False})
                pred = predict(model, waves[val], rr[val])
                _, sensitivity, f1, _ = precision_recall_fscore_support(
                    labels[val], pred, labels=LABELS, average=None, zero_division=0)
                row = {"model": model_name, "config": config_name, "seed": seed, "val_macro_f1": best_f1}
                row |= {f"f1_{c}": f1[k] for k, c in enumerate(CLASSES)}
                row |= {f"se_{c}": sensitivity[k] for k, c in enumerate(CLASSES)}
                rows.append(row)
                print(f"{model_name:7s} {config_name:14s} seed {seed}  val macro F1 {best_f1:.3f}"
                      f"  ({time.time() - started:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"tuning_{stage}.csv", index=False)
    summary = df.groupby(["model", "config"]).agg(
        f1_mean=("val_macro_f1", "mean"), f1_std=("val_macro_f1", "std"),
        **{f"se_{c}": (f"se_{c}", "mean") for c in CLASSES})
    print("\nValidation patients, mean over seeds:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
