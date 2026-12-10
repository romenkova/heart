from pathlib import Path

import numpy as np
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "mitdb"
CACHE = ROOT / "data" / "beats.npz"
RESULTS = ROOT / "results"

FS = 360
BEFORE = 90  # 250 ms before the R-peak
AFTER = 144  # 400 ms after
CONTEXT = 360  # ±1 s around the beat, for the context CNN
CONTEXT_DOWNSAMPLE = 2

# de Chazal et al. 2004 inter-patient split; paced records 102, 104, 107, 217 excluded.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
       124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
       212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
# Held out of DS1 for early stopping. Not 208: it holds almost every F beat in DS1.
VAL = [118, 124, 223]

# Q is left out: after removing paced records it has almost no beats.
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}
CLASSES = ["N", "S", "V", "F"]

# Every beat annotation, including unclassifiable ones, so RR intervals stay correct.
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")


def download():
    if not (DATA_DIR / "100.dat").exists():
        wfdb.dl_database("mitdb", str(DATA_DIR))


def clean(signal):
    baseline = median_filter(median_filter(signal, size=71), size=215)
    b, a = butter(3, 40, fs=FS, btype="low")
    return filtfilt(b, a, signal - baseline)


def load_record(record):
    """Filtered MLII signal plus R-peak positions and symbols of all beat annotations."""
    path = str(DATA_DIR / str(record))
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    signal = rec.p_signal[:, rec.sig_name.index("MLII")]
    symbols = np.array(ann.symbol)
    is_beat = np.isin(symbols, list(BEAT_SYMBOLS))
    return clean(signal), ann.sample[is_beat], symbols[is_beat]


def rr_features(peaks):
    """Per-beat RR features in seconds, plus the same divided by the patient's mean RR.

    Only uses R-peak times, never labels, so it is fair to compute on test patients too.
    """
    rr = np.diff(peaks) / FS
    pre = np.r_[np.nan, rr]
    post = np.r_[rr, np.nan]
    local = np.array([np.nan] + [pre[max(1, i - 9):i + 1].mean() for i in range(1, len(pre))])
    patient = rr.mean()
    return np.column_stack([pre, post, local, pre / patient, post / patient, local / patient])


def build_beats():
    """All labelled beats of DS1 and DS2, cached to data/beats.npz."""
    if CACHE.exists():
        beats = dict(np.load(CACHE))
        if "context" in beats:
            return beats

    download()
    waves, contexts, rrs, labels, records, samples = [], [], [], [], [], []
    for record in DS1 + DS2:
        signal, peaks, symbols = load_record(record)
        rr = rr_features(peaks)
        # Edge padding keeps beats near the record ends, so the beat set matches the 1-beat windows.
        padded = np.pad(signal, CONTEXT, mode="edge")
        for i in range(1, len(peaks) - 1):
            label = AAMI.get(symbols[i])
            peak = peaks[i]
            if label is None or peak < BEFORE or peak + AFTER > len(signal):
                continue
            waves.append(signal[peak - BEFORE:peak + AFTER])
            contexts.append(padded[peak:peak + 2 * CONTEXT:CONTEXT_DOWNSAMPLE])
            rrs.append(rr[i])
            labels.append(CLASSES.index(label))
            records.append(record)
            samples.append(peak)

    beats = {
        "waves": np.array(waves, dtype=np.float32),
        "context": np.array(contexts, dtype=np.float32),
        "rr": np.array(rrs, dtype=np.float32),
        "labels": np.array(labels),
        "records": np.array(records),
        "samples": np.array(samples),
    }
    np.savez(CACHE, **beats)
    return beats
