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

7. **RR features** (`rr_features`): pre-RR, post-RR, and local RR (mean of the last 10), each also divided by the patient's mean RR. They use only peak times and no labels, so computing them on test patients is legitimate. The patient's mean RR comes from the test patient's own recording, so the model adapts to each new patient's heart rate without ever seeing their labels.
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

## Tuning the CNN

Baseline is tag `v0.1.0`. All tuning uses the inter-patient protocol and is judged **only on the validation patients (118, 124, 223)**. DS2 is evaluated once, at the end, with the chosen config. Every config runs with 3 seeds (0, 1, 2), and results are reported as mean ± std, because one run is too noisy to compare.

Caveat: the validation patients have only 19 F beats, so the F part of macro F1 is noisy.

What was done:

1. **Made CNN training configurable** (`train_cnn` in `ecg/run.py`). The defaults are the v0.1.0 settings. Options:
   - `epochs`, `lr`
   - `cosine`: cosine LR schedule
   - `weight_power`: class-weight strength. 1 = balanced, 0.5 = square root, 0 = none.
   - `beat_norm`: each beat scaled to unit std, so amplitude differences between patients disappear
   - `augment`: random ±20% amplitude, baseline offset, noise, and a ±5-sample shift
2. **Moved CNN training to the GPU** (Apple MPS, falls back to CUDA or CPU). A benchmark of 100 training batches gave 4.3 ms/batch on MPS vs 80 ms on CPU (the CPU was also busy with another job at the time). The DataLoader is replaced with plain index batching on the device. Because of this, runs aren't bit-identical to v0.1.0, so the baseline is re-run under the same conditions.
3. **Tuning script** (`ecg/tune.py`): `uv run python -m ecg.tune <stage>` runs every config × seed for CNN and CNN+RR and writes `results/tuning_<stage>.csv`.
4. **Stage 1, one change at a time** against the baseline: long+cosine (40 epochs), sqrt weights, beat norm, augment.

### Stage 1 results

Validation patients, mean over 3 seeds. Macro F1 is over N/S/V/F; Se = sensitivity. Raw rows are in `results/tuning_1.csv`.

| model | config | macro F1 | ± std | Se N | Se S | Se V | Se F |
|---|---|---|---|---|---|---|---|
| CNN | baseline | 0.436 | 0.031 | 0.941 | 0.140 | 0.540 | 0.053 |
| CNN | long+cosine | **0.444** | 0.011 | 0.958 | 0.177 | 0.485 | 0.053 |
| CNN | beat norm | 0.417 | 0.013 | 0.920 | 0.005 | 0.608 | 0.193 |
| CNN | augment | 0.421 | 0.060 | 0.993 | 0.002 | 0.528 | 0.088 |
| CNN | sqrt weights | 0.393 | 0.012 | 0.964 | 0.040 | 0.441 | 0.088 |
| CNN+RR | baseline | 0.546 | 0.029 | 0.994 | 0.227 | 0.660 | 0.193 |
| CNN+RR | long+cosine | **0.562** | 0.033 | 0.996 | 0.343 | 0.587 | 0.105 |
| CNN+RR | augment | 0.522 | 0.024 | 0.942 | 0.183 | 0.701 | 0.421 |
| CNN+RR | beat norm | 0.476 | 0.018 | 0.932 | 0.152 | 0.603 | 0.228 |
| CNN+RR | sqrt weights | 0.477 | 0.018 | 0.998 | 0.105 | 0.557 | 0.070 |

Takeaways:
- None of the training tweaks fixes the CNN. Long+cosine is best for both models, but it gains less than one std over the baseline, so it may be noise.
- Softer class weights and beat normalisation make things worse. Rare classes need the strong weights, and amplitude carries real information (V beats are big).
- Plain CNN S sensitivity stays near zero in every config. The cause is structural: the CNN sees one beat (650 ms) and cannot see whether it came early. Adding RR is still the single biggest gain.
- Three validation patients are a small, noisy yardstick (only 19 F beats). Different configs win on different classes.

### Stage 2: context window + patient-wise CV

Committed stage 1 as tag `v0.2.0`, then:

1. **Context window** (`ecg/data.py`): every beat also stores ±1 s of signal around it (720 samples downsampled ×2 → 360), so the CNN sees the neighbouring beats and can learn timing itself. The signal is edge-padded so beats near the record ends are kept and the beat set stays identical. The beat cache rebuilds automatically if it has no `context`.
2. **Position-aware pooling** (`ecg/models.py`, `pool_bins`): with global average pooling the CNN can't tell which of the 2–3 beats in the window it is classifying. The context model pools into 10 time bins and flattens. 10 rather than 8 because MPS needs the pooled length (90) to divide evenly. `pool_bins=1` is the old model.
3. **Patient-wise 4-fold CV on DS1** (`ecg/tune.py`) replaces the 3 validation patients, which proved too noisy:
   - The 22 DS1 patients are sorted by S-beat count and dealt round-robin into 4 folds, so every fold has some S.
   - Each patient is predicted once while held out, and macro F1 is computed over all DS1 out-of-fold predictions together.
   - Folds: [209, 220, 108, 112, 106, 122], [201, 223, 101, 203, 109, 230], [207, 124, 205, 208, 115], [118, 114, 215, 116, 119].
   - Caveat: patient 208 holds 372 of DS1's 414 F beats, so when its fold is held out, training sees almost no F.
4. **Fixed-length training** (`train_cnn` with `val=None`): 40 epochs with cosine LR (the stage 1 winner), keeping the last model. No early stopping, so the held-out fold is never used for model selection. Measured on MPS: 1.0 s/epoch for 1 beat and 2.1 s/epoch for context, about 50 min for the whole stage.
5. **Stage 2 configs**, CNN and CNN+RR, 3 seeds each: `1 beat` vs `context`.

### Stage 2 results

Macro F1 on DS1 out-of-fold predictions (4-fold patient-wise CV), mean ± std over 3 seeds, and mean sensitivity per class:

| Model | Input | Macro F1 | Se N | Se S | Se V | Se F |
|---|---|---|---|---|---|---|
| CNN | 1 beat | 0.339 ± 0.005 | 0.672 | 0.067 | 0.821 | 0.126 |
| CNN | context | **0.374 ± 0.009** | 0.830 | 0.126 | 0.874 | 0.005 |
| CNN+RR | 1 beat | **0.383 ± 0.009** | 0.761 | 0.192 | 0.835 | 0.216 |
| CNN+RR | context | 0.379 ± 0.019 | 0.836 | 0.134 | 0.878 | 0.005 |

Takeaways:
- These numbers are lower than stage 1's because CV is a harder test: all 22 DS1 patients are held out in turn, not 3. Don't compare them with stage 1 or v0.1.0.
- **The context window helps the plain CNN** (+0.035, well outside the seed spread). With the neighbouring beats in view, it catches twice as many S beats and makes fewer false alarms on N. So the CNN can learn some timing from the raw signal by itself.
- **It adds nothing on top of the RR features.** CNN+RR scores the same with either input, and S sensitivity is actually lower with context (0.13 vs 0.19). The explicit RR features still carry timing better than the CNN learns it.
- **With context, F drops to ~0 for both models.** In CV, F mostly means patient 208, and the context models don't catch its F beats at all, which the 1-beat models partly do. The reason is unknown; one possibility is that the ×2 downsampling of the context window loses fine shape detail.
- S stays the weak class for every model (F1 under 0.1 in CV).
- Decision: keep **CNN+RR with the 1-beat input** as the CNN to beat. Context isn't worth the cost (1.5× training time, worse on S and F).

## Known gaps / next steps

- Single seed, no confidence intervals. Run 3–5 seeds and report mean ± std.
- The intra-patient CNN is undertrained (0.72 vs 0.91 for kNN). Try more epochs and an LR schedule.
- No hyperparameter tuning yet (SVM C/gamma, k, CNN size). Tune on the validation patients only.
- Feature importance for the "which metrics matter" question: an ablation (drop the RR features, drop the morphology features) or permutation importance on DS2.
- Optional, from the proposal: genetic-algorithm feature selection.
