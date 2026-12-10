"""CNN tuning on DS1 only. DS2 is never touched here.

Usage: python -m ecg.tune <stage>   (writes results/tuning_<stage>.csv)

Stage 1 scores on the 3 validation patients with early stopping.
Stage 2+ uses patient-wise k-fold CV over DS1 and fixed-length training.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from ecg.data import CLASSES, DS1, RESULTS, build_beats
from ecg.run import LABELS, make_splits, predict, train_cnn

SEEDS = [0, 1, 2]
FOLDS = 4

LONG = {"epochs": 40, "cosine": True}

STAGES = {
    # One change at a time against the v0.1.0 baseline.
    "1": {
        "baseline": {},
        "long+cosine": LONG,
        "sqrt weights": {"weight_power": 0.5},
        "beat norm": {"beat_norm": True},
        "augment": {"augment": True},
    },
    # One beat vs ±1 s of context, so the CNN can see timing on its own.
    "2": {
        "1 beat": LONG,
        # MPS needs the pooled length (360 / 4 = 90) divisible by the bin count.
        "context": {**LONG, "input": "context", "pool_bins": 10},
    },
}


def ds1_folds(beats):
    """Patients of DS1 dealt round-robin into folds, sorted by S count so every fold gets some."""
    records, labels = beats["records"], beats["labels"]
    s_counts = {r: int(((records == r) & (labels == CLASSES.index("S"))).sum()) for r in DS1}
    ordered = sorted(DS1, key=lambda r: -s_counts[r])
    return [ordered[k::FOLDS] for k in range(FOLDS)]


def score(y_true, y_pred):
    _, sensitivity, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    row = {"macro_f1": f1.mean()}
    row |= {f"f1_{c}": f1[k] for k, c in enumerate(CLASSES)}
    row |= {f"se_{c}": sensitivity[k] for k, c in enumerate(CLASSES)}
    return row


def validation_run(beats, use_rr, config):
    train, val, _ = make_splits(beats)["inter"]
    model, waves, rr, _ = train_cnn(beats, train, val, use_rr, config)
    return score(beats["labels"][val], predict(model, waves[val], rr[val]))


def cv_run(beats, use_rr, config):
    """Out-of-fold predictions for every DS1 beat, scored together."""
    records, labels = beats["records"], beats["labels"]
    ds1 = np.flatnonzero(np.isin(records, DS1))
    pred = np.full(len(labels), -1)
    for fold in ds1_folds(beats):
        held_out = np.flatnonzero(np.isin(records, fold))
        train = np.setdiff1d(ds1, held_out)
        model, waves, rr, _ = train_cnn(beats, train, None, use_rr, config)
        pred[held_out] = predict(model, waves[held_out], rr[held_out])
    return score(labels[ds1], pred[ds1])


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "1"
    run = validation_run if stage == "1" else cv_run
    beats = build_beats()
    if run is cv_run:
        print("folds:", ds1_folds(beats))

    rows = []
    for model_name, use_rr in [("CNN", False), ("CNN+RR", True)]:
        for config_name, config in STAGES[stage].items():
            for seed in SEEDS:
                started = time.time()
                row = run(beats, use_rr, {**config, "seed": seed, "verbose": False})
                rows.append({"model": model_name, "config": config_name, "seed": seed} | row)
                print(f"{model_name:7s} {config_name:14s} seed {seed}  macro F1 {row['macro_f1']:.3f}"
                      f"  ({time.time() - started:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"tuning_{stage}.csv", index=False)
    summary = df.groupby(["model", "config"]).agg(
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        **{f"se_{c}": (f"se_{c}", "mean") for c in CLASSES})
    print("\nMean over seeds:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
