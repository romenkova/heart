"""Final test: each family's chosen config, trained on all of DS1, tested once on DS2.

Picks follow the rule in README "Choosing the final models", fixed before DS2 was run.
Writes results/final_metrics.csv and results/final_predictions.csv.
"""
import numpy as np
import pandas as pd

from ecg.data import CLASSES, DS1, DS2, RESULTS, build_beats
from ecg.features import handcrafted
from ecg.run import cap_normal, metric_rows, predict, train_cnn
from ecg.tune import LONG, SEEDS, knn, svm

SKLEARN_PICKS = {
    "kNN k=1": lambda: knn(1),
    "SVM C=0.03": lambda: svm(0.03),
}
CNN_PICKS = {
    "CNN context": (False, {**LONG, "input": "context", "pool_bins": 10}),
    "CNN+RR 1 beat": (True, LONG),
}


def main():
    beats = build_beats()
    records, labels = beats["records"], beats["labels"]
    train = np.flatnonzero(np.isin(records, DS1))
    test = np.flatnonzero(np.isin(records, DS2))
    X = handcrafted(beats["waves"], beats["rr"])

    metrics, predictions = [], []

    def record(name, seed, pred):
        for row in metric_rows("final", name, labels[test], pred):
            metrics.append(row | {"seed": seed})
        if seed in (None, SEEDS[0]):
            predictions.append(pd.DataFrame({
                "record": records[test], "sample": beats["samples"][test],
                "true": np.array(CLASSES)[labels[test]], "model": name,
                "pred": np.array(CLASSES)[pred],
            }))

    for name, make_model in SKLEARN_PICKS.items():
        print(name, flush=True)
        fit_on = cap_normal(train, labels)
        model = make_model().fit(X[fit_on], labels[fit_on])
        record(name, None, model.predict(X[test]))

    for name, (use_rr, config) in CNN_PICKS.items():
        for seed in SEEDS:
            print(name, "seed", seed, flush=True)
            model, waves, rr, _ = train_cnn(beats, train, None, use_rr, {**config, "seed": seed, "verbose": False})
            record(name, seed, predict(model, waves[test], rr[test]))

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(RESULTS / "final_metrics.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS / "final_predictions.csv", index=False)

    summary = metrics.groupby(["model", "class"]).agg(
        f1=("f1", "mean"), f1_std=("f1", "std"),
        sensitivity=("sensitivity", "mean"), precision=("precision", "mean"))
    print("\nDS2, mean over seeds for the CNNs:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
