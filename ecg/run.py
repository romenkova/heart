"""Train every model under both protocols, write results/metrics.csv and results/predictions.csv."""
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from ecg.data import CLASSES, DS1, DS2, RESULTS, VAL, build_beats
from ecg.features import handcrafted
from ecg.models import BeatCNN

SEED = 0
EPOCHS = 15
N_CAP = 10000
LABELS = list(range(len(CLASSES)))
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 256


def make_splits(beats):
    """Index arrays (train, val, test) for each protocol."""
    records, labels = beats["records"], beats["labels"]
    ds1 = np.flatnonzero(np.isin(records, DS1))

    train, test = train_test_split(ds1, test_size=0.2, stratify=labels[ds1], random_state=SEED)
    train, val = train_test_split(train, test_size=0.1, stratify=labels[train], random_state=SEED)
    intra = (train, val, test)

    in_val = np.isin(records, VAL)
    inter = (
        np.flatnonzero(np.isin(records, DS1) & ~in_val),
        np.flatnonzero(in_val),
        np.flatnonzero(np.isin(records, DS2)),
    )
    return {"intra": intra, "inter": inter}


def cap_normal(idx, labels):
    # SVC training is roughly O(n²), so N beats are subsampled to keep it to minutes.
    rng = np.random.default_rng(SEED)
    normal = idx[labels[idx] == 0]
    other = idx[labels[idx] != 0]
    if len(normal) > N_CAP:
        normal = rng.choice(normal, N_CAP, replace=False)
    return np.concatenate([normal, other])


def run_sklearn(model, beats, X, train, val, test):
    train = cap_normal(train, beats["labels"])
    model.fit(X[train], beats["labels"][train])
    return model.predict(X[test])


def run_knn(beats, X, train, val, test):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    return run_sklearn(model, beats, X, train, val, test)


def run_svm(beats, X, train, val, test):
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return run_sklearn(model, beats, X, train, val, test)


def predict(model, waves, rr):
    model.eval()
    with torch.no_grad():
        return torch.cat([
            model(w, r).argmax(1) for w, r in zip(waves.split(4096), rr.split(4096))
        ]).cpu().numpy()


# Defaults are the v0.1.0 settings; runs aren't bit-identical to it (GPU, different batching).
CNN_DEFAULTS = {
    "epochs": EPOCHS,
    "lr": 1e-3,
    "cosine": False,
    "weight_power": 1.0,  # 1 = fully balanced class weights, 0.5 = sqrt, 0 = none
    "f_weight_scale": 1.0,  # extra multiplier on the F class weight only
    "beat_norm": False,
    "augment": False,
    "seed": SEED,
    "verbose": True,
    "input": "waves",  # "waves" = one beat, "context" = ±1 s around it
    "pool_bins": 1,
    # "none" = the beat; "subtract" = beat minus the patient's median beat; "both" = the two as channels
    "template": "none",
}


def augment(waves):
    """Random amplitude scale, baseline offset, noise and a small time shift, per batch."""
    n = len(waves)
    scale = 1 + 0.2 * (2 * torch.rand(n, 1, 1, device=waves.device) - 1)
    offset = 0.1 * torch.randn(n, 1, 1, device=waves.device)
    noise = 0.03 * torch.randn_like(waves)
    shift = int(torch.randint(-5, 6, (1,)))
    return torch.roll(waves, shift, dims=2) * scale + offset + noise


def subtract_patient_template(waves, records):
    """Each beat minus the median beat of its own record. Uses no labels, so it's fine on test patients."""
    out = np.empty_like(waves)
    for record in np.unique(records):
        mine = records == record
        out[mine] = waves[mine] - np.median(waves[mine], axis=0)
    return out


def train_cnn(beats, train, val, use_rr, config=None):
    """Returns (model, waves, rr, best validation macro F1).

    With val=None it trains for the full epochs and keeps the last model.
    """
    config = {**CNN_DEFAULTS, **(config or {})}
    torch.manual_seed(config["seed"])
    labels = beats["labels"]

    centred = beats[config["input"]] - beats[config["input"]].mean(1, keepdims=True)
    channels = []
    if config["template"] != "subtract":
        channels.append(centred)
    if config["template"] != "none":
        channels.append(subtract_patient_template(centred, beats["records"]))
    waves = np.stack(channels, axis=1)
    if config["beat_norm"]:
        waves = waves / (waves.std(2, keepdims=True) + 1e-6)
    else:
        waves = waves / waves[train].std(axis=(0, 2), keepdims=True)
    waves = torch.tensor(waves, dtype=torch.float32, device=DEVICE)
    if use_rr:
        rr = beats["rr"]
        rr = torch.tensor((rr - rr[train].mean(0)) / rr[train].std(0), device=DEVICE)
    else:
        rr = torch.zeros(len(labels), 0, device=DEVICE)
    y = torch.tensor(labels, device=DEVICE)

    counts = np.bincount(labels[train], minlength=len(CLASSES))
    weights = (len(train) / (len(CLASSES) * counts)) ** config["weight_power"]
    weights[CLASSES.index("F")] *= config["f_weight_scale"]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))

    model = BeatCNN(n_rr=rr.shape[1], pool_bins=config["pool_bins"], in_channels=len(channels)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = None
    if config["cosine"]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    train_t = torch.tensor(train, device=DEVICE)

    best_f1, best_state = -1.0, None
    for epoch in range(config["epochs"]):
        model.train()
        order = train_t[torch.randperm(len(train_t), device=DEVICE)]
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            wb, rb, yb = waves[batch], rr[batch], y[batch]
            if config["augment"]:
                wb = augment(wb)
            optimizer.zero_grad()
            loss_fn(model(wb, rb), yb).backward()
            optimizer.step()
        if scheduler:
            scheduler.step()
        if val is None:
            continue
        val_f1 = f1_score(labels[val], predict(model, waves[val], rr[val]),
                          labels=LABELS, average="macro", zero_division=0)
        if config["verbose"]:
            print(f"    epoch {epoch + 1:2d}  val macro F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, waves, rr, best_f1


def run_cnn(beats, train, val, test, use_rr, config=None):
    model, waves, rr, _ = train_cnn(beats, train, val, use_rr, config)
    return predict(model, waves[test], rr[test])


def metric_rows(protocol, model, y_true, y_pred):
    precision, sensitivity, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    rows = [
        {"protocol": protocol, "model": model, "class": CLASSES[k], "sensitivity": sensitivity[k],
         "precision": precision[k], "f1": f1[k], "support": support[k]}
        for k in LABELS
    ]
    rows.append({"protocol": protocol, "model": model, "class": "macro", "sensitivity": sensitivity.mean(),
                 "precision": precision.mean(), "f1": f1.mean(), "support": support.sum()})
    return rows


def main():
    beats = build_beats()
    X = handcrafted(beats["waves"], beats["rr"])
    models = {
        "kNN": run_knn,
        "SVM": run_svm,
        "CNN": lambda b, X, tr, va, te: run_cnn(b, tr, va, te, use_rr=False),
        "CNN+RR": lambda b, X, tr, va, te: run_cnn(b, tr, va, te, use_rr=True),
    }

    metrics, predictions = [], []
    for protocol, (train, val, test) in make_splits(beats).items():
        for name, run in models.items():
            print(f"{protocol} / {name}")
            pred = run(beats, X, train, val, test)
            metrics += metric_rows(protocol, name, beats["labels"][test], pred)
            if protocol == "inter":
                predictions.append(pd.DataFrame({
                    "record": beats["records"][test], "sample": beats["samples"][test],
                    "true": np.array(CLASSES)[beats["labels"][test]], "model": name,
                    "pred": np.array(CLASSES)[pred],
                }))

    RESULTS.mkdir(exist_ok=True)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS / "predictions.csv", index=False)

    print("\nMacro F1, seen (intra) vs unseen (inter) patients:")
    print(metrics[metrics["class"] == "macro"].pivot(index="model", columns="protocol", values="f1").round(3))
    print("\nUnseen patients, per class:")
    inter = metrics[(metrics.protocol == "inter") & (metrics["class"] != "macro")]
    print(inter.pivot(index="model", columns="class", values=["sensitivity", "precision"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
