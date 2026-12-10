# Heartbeat classification for unseen patients — prototype

MIT-BIH Arrhythmia DB, MLII lead, AAMI classes N / S / V / F, de Chazal inter-patient split.

## Run

```
uv sync
uv run python -m ecg.run       # ~10 min on CPU, writes results/
uv run streamlit run app.py    # results explorer
uv run python -m ecg.game_data # builds results/game.json for the game
uv run uvicorn game.server:app # game at http://127.0.0.1:8000
```

The first run downloads MIT-BIH into `data/mitdb/` and caches the segmented beats in `data/beats.npz`.

## What was done, step by step

1. **Environment.** `uv`, Python 3.12, deps in `pyproject.toml` (wfdb, numpy, scipy, scikit-learn, PyWavelets, torch, pandas, streamlit, plotly).
2. **Data** (`ecg/data.py`). Downloaded `mitdb` from PhysioNet with `wfdb.dl_database`. Took the MLII channel by name, because record 114 has it as the second channel.
3. **Split.** DS1 (22 records) for training and DS2 (22 records) as unseen patients, following de Chazal 2004. Paced records 102, 104, 107 and 217 are excluded.
4. **Filtering.** Baseline removal with two median filters (200 ms, then 600 ms) subtracted from the signal, then a 40 Hz Butterworth low-pass (`filtfilt`).
5. **Segmentation.** Windows are centred on the **annotated** R-peaks (an assumption, no QRS detector): 90 samples before and 144 after (250 ms / 400 ms at 360 Hz). The first and last beat of each record are dropped.
6. **Labels.** Mapped to AAMI: N = {N, L, R, e, j}, S = {A, a, J, S}, V = {V, E}, F = {F}. Q is dropped because it is almost empty without the paced records. Beat counts:

   | | N | S | V | F |
   |---|---|---|---|---|
   | DS1 | 45 824 | 943 | 3 788 | 414 |
   | DS2 | 44 218 | 1 836 | 3 219 | 388 |

7. **RR features** (`rr_features`): pre-RR, post-RR, and local RR (mean of the last 10), each also divided by the patient's mean RR. They use only peak times and no labels, so computing them on test patients is legitimate.
8. **Hand-crafted features** (`ecg/features.py`): the 6 RR features, the db1 level-3 wavelet approximation of the beat (30 coefficients), and max/min/std amplitude.
9. **Models:**
   - **kNN** (k = 5) and **SVM** (RBF, `class_weight="balanced"`) on the hand-crafted features, standardized. N is subsampled to 10 000 training beats to keep SVM training fast.
   - **CNN** (`ecg/models.py`): 3 conv blocks over the raw beat window, then an MLP head. Weighted cross-entropy, Adam with lr 1e-3, 15 epochs.
   - **CNN+RR** (hybrid): the same CNN with the 6 RR features concatenated before the head.
10. **Protocols** (`ecg/run.py`):
    - **intra (seen):** random stratified 80/20 split of DS1 beats, so the same patients appear on both sides. 10% of train is used as validation.
    - **inter (unseen):** train on DS1 minus records 118, 124 and 223, validate on those three, test on DS2. DS2 is never used for tuning or early stopping.
11. **Early stopping** (CNNs): keep the epoch with the best validation macro F1.
12. **Metrics:** per-class sensitivity, precision and F1, plus macro F1, written to `results/metrics.csv`. Predictions on DS2 go to `results/predictions.csv`.
13. **Demo** (`app.py`), written for non-experts. You pick a DS2 patient and a model, both in plain language, and get:
    - headline numbers for that patient (accuracy, irregular beats found, false alarms)
    - a 10 s ECG window where each beat is marked with its predicted class (× = wrong) and a "jump to next mistake" button
    - a per-type table for that patient (right / missed / wrongly called this)
    - sensitivity and precision over all unseen patients, phrased as "finds this many" and "when it says this type, it's right"
    - a seen-vs-unseen bar chart of macro F1
14. **Moved `RESULTS`** into `ecg/data.py`, so the app and the game don't import torch just to find the results folder.
15. **Game rounds** (`ecg/game_data.py`):
    - Cut every DS2 record into 10 s strips. A strip is kept only if every beat in it has a label (so every visible beat is clickable and scored), it has at least 8 beats, and at most 5 are irregular.
    - Each strip is sorted by its true labels: easy (only V), hard (only S), mixed (several types, or F), normal (none).
    - Up to 40 strips are sampled per tier, at most 5 per patient. The result is 150 strips (only 30 mixed exist).
    - Each beat stores its true label and the CNN+RR prediction, which comes from the existing `predictions.csv` (no live inference).
    - Two tutorial strips (one V, one S) come from DS1 training patients, so the tutorial doesn't spoil the test set.
    - The signal is downsampled to 180 Hz to keep `game.json` at about 2 MB.
16. **Game server** (`game/server.py`, FastAPI):
    - `GET /api/game` returns 10 strips in the order easy ×3, normal, mixed ×2, hard, normal, hard ×2. Only the signal and the beat times are sent, no labels.
    - `POST /api/rounds/{id}/check` takes the player's picks and returns the truth, the CNN's picks and both scores. The answers stay server-side.
    - Scoring: +1 per irregular beat caught, −1 per normal beat flagged.
    - `game/static/` is served at `/`.
17. **Game frontend** (`game/static/`, plain HTML/JS/canvas):
    - Screens: intro → tutorial → 10 strips → final score.
    - The strip is drawn on ECG-paper grid. The player clicks the dot above a beat to flag it.
    - After locking in, the real irregular beats are shaded and two lanes show the player and the CNN: caught / missed / false alarm.

## First results (seed 0, single run)

Macro F1 (N, S, V, F):

| model | seen (intra) | unseen (inter) |
|---|---|---|
| kNN | 0.912 | 0.456 |
| SVM | 0.851 | 0.427 |
| CNN | 0.719 | 0.361 |
| CNN+RR | 0.763 | **0.519** |

Unseen patients, sensitivity / precision:

| model | N | S | V | F |
|---|---|---|---|---|
| kNN | 0.926 / 0.945 | 0.111 / 0.135 | 0.828 / 0.704 | 0.008 / 0.003 |
| SVM | 0.761 / 0.961 | 0.298 / 0.306 | 0.926 / 0.374 | 0.147 / 0.012 |
| CNN | 0.802 / 0.941 | 0.052 / 0.019 | 0.845 / 0.402 | 0.003 / 0.005 |
| CNN+RR | 0.792 / 0.977 | 0.656 / 0.332 | 0.926 / 0.640 | 0.034 / 0.002 |

Takeaways so far:
- Every model drops hard on unseen patients, roughly by half in macro F1.
- The plain CNN is worst on unseen S beats (sensitivity 0.05). Adding the RR features raises it to 0.66: S beats are recognised by timing, not by shape.
- F is basically undetectable on unseen patients by any model.

## Known gaps / next steps

- Single seed, no confidence intervals. Run 3–5 seeds and report mean ± std.
- The intra-patient CNN is undertrained (0.72 vs 0.91 for kNN). Try more epochs and an LR schedule.
- No hyperparameter tuning yet (SVM C/gamma, k, CNN size). Tune on the validation patients only.
- Feature importance for the "which metrics matter" question: an ablation (drop the RR features, drop the morphology features) or permutation importance on DS2.
- Optional, from the proposal: genetic-algorithm feature selection.
