"""Build results/game.json: ECG strips for the Human vs CNN game. Run ecg.run first."""
import json

import numpy as np
import pandas as pd

from ecg.data import CLASSES, DS1, DS2, FS, RESULTS, build_beats, load_record

MODEL = "CNN+RR template"
WINDOW_S = 10
TUTORIAL_S = 6
DOWNSAMPLE = 2
MAX_IRREGULAR = 5
PER_TIER = 40
PER_RECORD = 5
SEED = 0


def tier(true_labels):
    irregular = set(true_labels) - {"N"}
    if not irregular:
        return "normal"
    if irregular == {"V"}:
        return "easy"
    if irregular == {"S"}:
        return "hard"
    return "mixed"


def strip(signal, start, seconds):
    return np.round(signal[start:start + seconds * FS:DOWNSAMPLE], 3).tolist()


def candidate_rounds(preds):
    candidates = []
    for record in DS2:
        signal, peaks, _ = load_record(record)
        rec = preds[preds.record == record]
        for start in range(0, len(signal) - WINDOW_S * FS, WINDOW_S * FS):
            end = start + WINDOW_S * FS
            beats = rec[(rec["sample"] >= start) & (rec["sample"] < end)]
            n_peaks = ((peaks >= start) & (peaks < end)).sum()
            # Every visible beat must be clickable and scored, so skip strips with unlabelled beats.
            if len(beats) != n_peaks or len(beats) < 8:
                continue
            if (beats.true != "N").sum() > MAX_IRREGULAR:
                continue
            candidates.append({
                "record": int(record),
                "start_s": start // FS,
                "tier": tier(beats.true),
                "signal": strip(signal, start, WINDOW_S),
                "beats": [
                    {"t": round((s - start) / FS, 3), "true": t, "cnn": p}
                    for s, t, p in zip(beats["sample"], beats.true, beats.pred)
                ],
            })
    return candidates


def pick_rounds(candidates):
    rng = np.random.default_rng(SEED)
    picked = []
    for name in ["easy", "mixed", "hard", "normal"]:
        pool = [c for c in candidates if c["tier"] == name]
        per_record = {}
        for i in rng.permutation(len(pool)):
            c = pool[i]
            if per_record.get(c["record"], 0) >= PER_RECORD:
                continue
            per_record[c["record"]] = per_record.get(c["record"], 0) + 1
            picked.append(c)
            if sum(per_record.values()) == PER_TIER:
                break
    for i, c in enumerate(picked):
        c["id"] = f"r{i:03d}"
    return picked


def tutorial_strip(beats, cls, signals):
    """A strip from a training patient with exactly one `cls` beat in the middle, the rest normal."""
    rng = np.random.default_rng(SEED)
    records, samples, labels = beats["records"], beats["samples"], beats["labels"]
    target = CLASSES.index(cls)
    for idx in rng.permutation(np.flatnonzero(np.isin(records, DS1) & (labels == target))):
        record = records[idx]
        start = samples[idx] - TUTORIAL_S * FS // 2
        end = start + TUTORIAL_S * FS
        in_window = (records == record) & (samples >= start) & (samples < end)
        if (labels[in_window] != 0).sum() != 1 or in_window.sum() < 5:
            continue
        if record not in signals:
            signals[record] = load_record(record)
        signal, peaks, _ = signals[record]
        if ((peaks >= start) & (peaks < end)).sum() != in_window.sum():
            continue
        return {
            "type": cls,
            "signal": strip(signal, start, TUTORIAL_S),
            "beats": [{"t": round((s - start) / FS, 3), "true": CLASSES[k]}
                      for s, k in zip(samples[in_window], labels[in_window])],
        }
    raise ValueError(f"No tutorial strip found for {cls}")


def main():
    preds = pd.read_csv(RESULTS / "followup_predictions.csv")
    preds = preds[preds.model == MODEL]
    rounds = pick_rounds(candidate_rounds(preds))

    signals = {}
    beats = build_beats()
    game = {
        "fs": FS / DOWNSAMPLE,
        "tutorial": [tutorial_strip(beats, "V", signals), tutorial_strip(beats, "S", signals)],
        "rounds": rounds,
    }
    (RESULTS / "game.json").write_text(json.dumps(game))
    print(pd.Series([r["tier"] for r in rounds]).value_counts().to_string())


if __name__ == "__main__":
    main()
