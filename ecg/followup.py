"""Follow-up after the final test: stage 5's pick, trained on all of DS1, one DS2 run.

Reported next to results/final_metrics.csv, never instead of it.
Writes results/followup_metrics.csv and results/followup_predictions.csv.
"""
import numpy as np
import pandas as pd

from ecg.data import CLASSES, DS1, DS2, RESULTS, build_beats
from ecg.run import metric_rows, predict, train_cnn
from ecg.tune import LONG, SEEDS

NAME = "CNN+RR template"
CONFIG = {**LONG, "template": "subtract"}


def main():
    beats = build_beats()
    records, labels = beats["records"], beats["labels"]
    train = np.flatnonzero(np.isin(records, DS1))
    test = np.flatnonzero(np.isin(records, DS2))

    metrics, predictions = [], []
    for seed in SEEDS:
        print("seed", seed, flush=True)
        model, waves, rr, _ = train_cnn(beats, train, None, True, {**CONFIG, "seed": seed, "verbose": False})
        pred = predict(model, waves[test], rr[test])
        for row in metric_rows("followup", NAME, labels[test], pred):
            metrics.append(row | {"seed": seed})
        if seed == SEEDS[0]:
            predictions.append(pd.DataFrame({
                "record": records[test], "sample": beats["samples"][test],
                "true": np.array(CLASSES)[labels[test]], "model": NAME,
                "pred": np.array(CLASSES)[pred],
            }))

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(RESULTS / "followup_metrics.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS / "followup_predictions.csv", index=False)
    print(metrics.groupby("class").agg(
        f1=("f1", "mean"), f1_std=("f1", "std"),
        sensitivity=("sensitivity", "mean"), precision=("precision", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
