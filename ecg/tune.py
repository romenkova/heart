"""CNN tuning on DS1 only. DS2 is never touched here.

Usage: python -m ecg.tune <stage>   (writes results/tuning_<stage>.csv)

Stage 1 scores on the 3 validation patients with early stopping.
Stage 2 uses patient-wise k-fold CV over DS1 and fixed-length training.
Stage 3 puts kNN and SVM through the same CV, over a small grid.
Stage 4 (CNN+RR only) scales down the F class weight, against false alarms on normal beats.
Stage 5 (CNN+RR only) subtracts each patient's median beat, against the same false alarms.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ecg.data import CLASSES, DS1, RESULTS, build_beats
from ecg.features import handcrafted
from ecg.run import LABELS, cap_normal, make_splits, predict, train_cnn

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
    # Balanced weights make one F beat count ~100x a normal one; F is mostly one DS1 patient.
    "4": {
        "F weight x1": LONG,
        "F weight x0.3": {**LONG, "f_weight_scale": 0.3},
        "F weight x0.1": {**LONG, "f_weight_scale": 0.1},
        "F weight x0.03": {**LONG, "f_weight_scale": 0.03},
    },
    # Patient adaptation without labels; baseline rerun also checks the channel refactor changed nothing.
    "5": {
        "baseline": LONG,
        "template subtract": {**LONG, "template": "subtract"},
        "template both": {**LONG, "template": "both"},
    },
}
STAGE_MODELS = {"4": [("CNN+RR", True)], "5": [("CNN+RR", True)]}


def knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def svm(c):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, class_weight="balanced"))


# Deterministic models, so one run each instead of 3 seeds.
BASELINES = {
    "kNN k=1": lambda: knn(1),
    "kNN k=5": lambda: knn(5),
    "kNN k=15": lambda: knn(15),
    "kNN k=31": lambda: knn(31),
    "kNN k=61": lambda: knn(61),
    "SVM C=0.01": lambda: svm(0.01),
    "SVM C=0.03": lambda: svm(0.03),
    "SVM C=0.1": lambda: svm(0.1),
    "SVM C=1": lambda: svm(1),
    "SVM C=10": lambda: svm(10),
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


def cv_baseline(beats, X, make_model):
    records, labels = beats["records"], beats["labels"]
    ds1 = np.flatnonzero(np.isin(records, DS1))
    pred = np.full(len(labels), -1)
    for fold in ds1_folds(beats):
        held_out = np.flatnonzero(np.isin(records, fold))
        train = cap_normal(np.setdiff1d(ds1, held_out), labels)
        model = make_model().fit(X[train], labels[train])
        pred[held_out] = model.predict(X[held_out])
    return score(labels[ds1], pred[ds1])


def baselines():
    beats = build_beats()
    X = handcrafted(beats["waves"], beats["rr"])
    rows = []
    for name, make_model in BASELINES.items():
        started = time.time()
        row = cv_baseline(beats, X, make_model)
        rows.append({"model": name.split()[0], "config": name} | row)
        print(f"{name:10s} macro F1 {row['macro_f1']:.3f}  ({time.time() - started:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tuning_3.csv", index=False)
    print()
    print(df[["config", "macro_f1"] + [f"se_{c}" for c in CLASSES]].round(3).to_string(index=False))


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "1"
    if stage == "3":
        baselines()
        return
    run = validation_run if stage == "1" else cv_run
    beats = build_beats()
    if run is cv_run:
        print("folds:", ds1_folds(beats))

    rows = []
    for model_name, use_rr in STAGE_MODELS.get(stage, [("CNN", False), ("CNN+RR", True)]):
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
        **{f"se_{c}": (f"se_{c}", "mean") for c in CLASSES},
        **{f"f1_{c}": (f"f1_{c}", "mean") for c in CLASSES})
    print("\nMean over seeds:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
