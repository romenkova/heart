# Heartbeat classification for unseen patients

• Kaggle notebook: [https://www.kaggle.com/code/margaritaromenkova/group3-margarita-dmitrii](https://www.kaggle.com/code/margaritaromenkova/group3-margarita-dmitrii)
• Interactive game based on the research: [https://heart.shpsm.dev](https://heart.shpsm.dev/)

MIT-BIH Arrhythmia DB, MLII lead, AAMI classes N / S / V / F, de Chazal inter-patient split.

## Run

```
uv sync
uv run python -m ecg.run       # first version, both protocols, writes results/
uv run python -m ecg.final     # final models on DS2, ~5 min on Apple GPU
uv run streamlit run app.py    # results explorer (final models)
uv run python -m ecg.game_data # builds results/game.json, opponent = final CNN+RR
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

### Stage 3: baselines under the same CV

Committed stage 2 as tag `v0.3.0`. The CNN now has patient-wise CV numbers, but kNN and SVM only had the old 3-patient numbers, so the hand-crafted vs CNN comparison wasn't like for like. Stage 3 (`python -m ecg.tune 3`) runs kNN and SVM through the same 4 folds, with the same N cap as before (10000 N beats per training set):

- kNN with k = 1, 5, 15, 31, 61.
- SVM (RBF, balanced class weights) with C = 0.01, 0.03, 0.1, 1, 10.
- The first grid stopped at k = 15 and C = 0.1, and both winners sat on its edge, so it was extended.
- Both are deterministic, so there's one run per config instead of 3 seeds.

### Stage 3 results

Same CV as stage 2. CNN+RR is the stage 2 result (mean of 3 seeds).

| Model | Macro F1 | F1 S | F1 V | F1 F | Se N | Se S | Se V | Se F |
|---|---|---|---|---|---|---|---|---|
| kNN k=1 | 0.372 | 0.124 | 0.477 | 0.010 | 0.807 | 0.230 | 0.747 | 0.027 |
| kNN k=5 | 0.383 | 0.081 | 0.533 | 0.011 | 0.869 | 0.108 | 0.713 | 0.022 |
| kNN k=15 | 0.397 | 0.056 | 0.595 | 0.006 | 0.909 | 0.055 | 0.700 | 0.012 |
| kNN k=31 | 0.400 | 0.042 | 0.614 | 0.007 | 0.927 | 0.037 | 0.670 | 0.012 |
| kNN k=61 | **0.403** | 0.031 | 0.629 | 0.009 | 0.944 | 0.024 | 0.643 | 0.012 |
| SVM C=0.01 | 0.385 | 0.088 | 0.542 | 0.054 | 0.769 | 0.171 | 0.745 | 0.360 |
| SVM C=0.03 | 0.394 | 0.112 | 0.572 | 0.036 | 0.768 | 0.274 | 0.787 | 0.205 |
| SVM C=0.1 | 0.391 | **0.142** | 0.527 | 0.038 | 0.766 | **0.340** | 0.815 | 0.169 |
| SVM C=1 | 0.344 | 0.075 | 0.465 | 0.016 | 0.708 | 0.217 | 0.871 | 0.058 |
| SVM C=10 | 0.330 | 0.059 | 0.443 | 0.008 | 0.698 | 0.165 | 0.868 | 0.027 |
| CNN+RR, 1 beat | 0.383 | 0.090 | 0.549 | 0.038 | 0.761 | 0.192 | 0.835 | 0.216 |

Takeaways:
- **On unseen patients, every model lands at 0.37–0.40 macro F1.** The hand-crafted models match CNN+RR, and the gaps are about the size of the CNN's seed spread (±0.01–0.02).
- **kNN's macro F1 is misleading.** It rises with k only because the model shifts towards predicting N: Se S falls from 0.23 to 0.02. A larger k would keep "winning" by giving up on S.
- **SVM with low C (0.03–0.1) is the best model on S**, the class that's hardest without seeing the patient: up to 0.34 sensitivity, against 0.19 for CNN+RR. Its optimum is inside the grid, so the grid covered it.
- Choosing by macro F1 alone would pick kNN k=61, a model that barely detects S. The final model should be chosen with S and F sensitivity in view, not by macro F1 alone.

### Choosing the final models

The rule is fixed and committed before DS2 is used for anything. Per model family, take the config with the best CV macro F1 among those with **CV S sensitivity ≥ 0.15**. If no config of a family qualifies, take its best macro F1 and say so.

The S floor is there because macro F1 alone rewards giving up on S: it would pick kNN k=61, which catches 2% of S beats. 0.15 means catching at least about 1 in 7.

| Family | Pick | CV macro F1 | CV Se S |
|---|---|---|---|
| kNN | k=1 | 0.372 | 0.230 |
| SVM | C=0.03 | 0.394 | 0.274 |
| CNN | context window | 0.374 | 0.126, no config qualifies |
| CNN+RR | 1 beat | 0.383 | 0.192 |

`python -m ecg.final` trains each pick on all of DS1 (CNNs: 40 epochs, cosine LR, 3 seeds, last model) and tests once on DS2. It writes `results/final_metrics.csv` and `results/final_predictions.csv`.

## Final results on unseen patients (DS2)

Run once with the picks above, trained on all of DS1. CNN rows are the mean ± std over 3 seeds.

| Model | Macro F1 | F1 N | F1 S | F1 V | F1 F | Se S | Se V | Se F |
|---|---|---|---|---|---|---|---|---|
| kNN k=1 | 0.414 | 0.852 | 0.096 | 0.661 | 0.047 | 0.184 | 0.888 | 0.209 |
| SVM C=0.03 | 0.402 | 0.848 | 0.253 | 0.505 | 0.003 | 0.244 | 0.940 | 0.021 |
| CNN, context window | 0.461 ± 0.026 | 0.922 | 0.149 | 0.760 | 0.014 | 0.156 | 0.948 | 0.050 |
| CNN+RR, 1 beat | **0.521 ± 0.022** | 0.883 | **0.471** | 0.698 | 0.032 | **0.652** | 0.918 | 0.236 |

Takeaways:
- **CNN+RR is the best model on unseen patients**, clearly ahead of both hand-crafted models (+0.11 macro F1, about 5× the seed std). The gap comes mostly from S: it catches 65% of S beats, against 18–24% for kNN and SVM.
- **CV on DS1 didn't predict this ranking.** In CV all four models scored 0.37–0.40. DS1 and DS2 are different patient groups, and DS2 has about twice as many S beats, so CV with 22 patients is still a rough guide.
- **Context helped the plain CNN on DS2 too:** 0.461 against 0.361 for the 1-beat CNN in v0.1.0. That supports stage 2's finding that the CNN learns some timing when it can see the neighbouring beats.
- **The tuned kNN and SVM did worse on DS2 than their v0.1.0 defaults** (kNN k=5: 0.456, SVM C=1: 0.427). The CV-picked configs didn't transfer. This is reported as is: changing the picks now would mean tuning on DS2.
- **F is unsolved by every model** (F1 ≤ 0.05). DS1 has 414 F beats and 372 of them belong to patient 208, so no model sees enough variety of F to generalise.
- CNN+RR's S F1 varies a lot between seeds (± 0.12), so a single-seed S number shouldn't be quoted for it.

### Did tuning make it better? v0.1.0 vs final

DS2 macro F1:

| Model | v0.1.0 (seed 0, untuned) | Final (tuned) | Change |
|---|---|---|---|
| CNN+RR (best) | 0.519 | 0.521 ± 0.022 | none |
| Plain CNN | 0.361 | 0.461 ± 0.026 | **+0.10**, from the context window |
| kNN | 0.456 (k=5) | 0.414 (k=1) | −0.04 |
| SVM | 0.427 (C=1) | 0.402 (C=0.03) | −0.03 |

- **Accuracy:** only the plain CNN really improved. The best model, CNN+RR, ended where it started, and the tuned kNN and SVM got worse because the CV-picked settings didn't carry over to DS2.
- **What improved is how much the numbers can be trusted:** 3 seeds with mean ± std instead of one run, patient-wise CV instead of 3 validation patients, selection rules committed before DS2, and negative results reported as they are.
- v0.1.0's CNN+RR 0.519 was a single seed. CNN+RR moves about ±0.02 between seeds, so that number was partly luck. The final 0.521 ± 0.022 is the one to quote.

## Follow-up after the final test: false alarms

This section comes *after* the DS2 test above. Those numbers stay the official result, and anything here is a labelled follow-up.

### What we saw

On DS2, the final CNN+RR flags 21% of normal beats as irregular (9,071 of 44,218), and 65% of its irregular calls are false alarms. Most of them are **normal beats called F** (5,205), concentrated in a few patients:
- patient 214: 1,831 bundle-branch-block beats (counted as N) called F
- patient 234: 1,249 normal beats called F

Hypothesis: DS1 has only 414 F beats, 372 of them from patient 208, and balanced class weights make each F beat count about 100× a normal beat in the loss. So the model learns "anything a bit unusual is F".

### Stage 4: scale down the F weight

`f_weight_scale` (`ecg/run.py`) multiplies the F class weight only. `python -m ecg.tune 4` runs CNN+RR (1 beat, 40 epochs, cosine) under the same 4-fold patient-wise CV on DS1, with 3 seeds and F weight × 1, 0.3, 0.1, 0.03.

The selection rule is the same as before, fixed before running: the best CV macro F1 among scales with CV S sensitivity ≥ 0.15. The pick then gets one DS2 run, reported next to the official result, not instead of it.

### Stage 4 results

CV on DS1, CNN+RR, mean over 3 seeds. Se N = share of normal beats left alone, so 1 − Se N is the false-alarm rate.

| F weight | Macro F1 | Se N | Se S | Se V | Se F |
|---|---|---|---|---|---|
| × 1 (final model) | **0.383 ± 0.009** | 0.761 | 0.192 | 0.835 | 0.216 |
| × 0.3 | 0.382 ± 0.009 | 0.776 | 0.192 | 0.853 | 0.134 |
| × 0.1 | 0.382 ± 0.011 | 0.788 | 0.204 | 0.876 | 0.074 |
| × 0.03 | 0.368 ± 0.006 | 0.785 | 0.201 | 0.890 | 0.010 |

Takeaways:
- **The hypothesis was mostly wrong.** Scaling the F weight down 10× cuts the CV false-alarm rate only from 24% to 21%. The model stops calling F, and part of those beats get called V instead (Se V goes up).
- **The rule picks × 1, the final model unchanged**, so there's no new DS2 run: it would repeat the official result.
- The false alarms on normal beats aren't caused by the F weight alone. More likely, some DS2 patients' normal beats look unlike anything labelled N in DS1, as with patient 214's bundle branch block. That's a patient-shift problem and stays an open limitation.

### Stage 5: subtract each patient's typical beat

The false alarms look like patient shift: some DS2 patients' normal beats (patient 214's bundle branch block) don't resemble any N in DS1. So the CNN gets each beat **minus the median beat of that patient's recording**, which shows how this beat differs from the patient's usual beat. Like the RR normalisation, this uses only the patient's own unlabelled recording.

- `template` option in `train_cnn` (`ecg/run.py`): `"subtract"` gives the CNN only the difference; `"both"` gives the raw beat and the difference as 2 input channels (`BeatCNN(in_channels=...)`).
- `python -m ecg.tune 5`: CNN+RR, 1 beat, 40 epochs, cosine, the same 4-fold patient-wise CV, 3 seeds. Configs: baseline, template subtract, template both.
- The baseline is rerun on purpose. It should reproduce stage 4's "F weight × 1" exactly, which checks that the 2-channel code change didn't alter the old model.
- **Rule, fixed before running:** the best CV macro F1 among configs with CV S sensitivity ≥ 0.15. If a template config wins, it gets one DS2 run, reported next to the official result, not instead of it. Se N, the false-alarm side, is reported for every config.

### Stage 5 results

CV on DS1, CNN+RR, mean over 3 seeds. The baseline reproduced stage 4's "F weight × 1" seed for seed (0.393 / 0.379 / 0.376), so the 2-channel code change didn't alter the old model.

| Input | CV macro F1 | Se N | Se S | Se V | Se F |
|---|---|---|---|---|---|
| beat (baseline) | 0.383 ± 0.009 | 0.761 | 0.192 | 0.835 | 0.216 |
| beat + difference | 0.521 ± 0.022 | 0.898 | 0.442 | 0.883 | 0.196 |
| **difference only** | **0.549 ± 0.014** | 0.910 | 0.563 | 0.853 | 0.414 |

The rule picks **difference only**. It was then trained on all of DS1 and run once on DS2 (`python -m ecg.followup`, 3 seeds):

| DS2 | Macro F1 | F1 N | F1 S | F1 V | F1 F | Normal beats falsely flagged |
|---|---|---|---|---|---|---|
| Official final CNN+RR (v0.4.0) | 0.521 ± 0.022 | 0.883 | 0.471 | 0.698 | 0.032 | 9,071 (20.5%) |
| **Follow-up: CNN+RR + template** | **0.705 ± 0.004** | 0.963 | 0.424 | 0.927 | 0.509 | 2,323 (5.3%) |

The false-alarm count is from seed 0. Patient 214 went from 1,840 false alarms to 4, and patient 234 from 1,249 to 2.

Why it works so much better:
- **The old model's problem:** it learned what "normal" looks like from the 22 DS1 patients. But normal beats differ a lot between people (electrode placement, heart position, conditions like bundle branch block). So a new patient whose normal beats look unusual gets flooded with false alarms. Patient 214's normal beats are all bundle-branch-block shaped, and the old model called 1,840 of them irregular.
- **The fix:** most of anyone's beats are normal, so the median of all their beats is essentially their personal normal beat. After subtracting it:
  - normal beats become a nearly flat line, whatever that person's "normal" looks like;
  - abnormal beats leave a big difference, because they don't match the template.
- **So the question changes** from "does this look like the training patients' normal beats?" to "is this beat different from *this* patient's usual?". The second question works the same for every patient, much as a cardiologist reads an ECG against the patient's own baseline.
- **Why S didn't improve:** S beats have a nearly normal shape and are only early in timing, so after subtraction they look flat too. Their only clue is timing, which comes from the RR features, and those didn't change.

Takeaways:
- **Patient shift was the problem, and subtracting each patient's typical beat fixes most of it.** False alarms fall about 4×, V F1 rises from 0.70 to 0.93, and F, unsolved by every earlier model, reaches F1 0.51.
- S F1 stays about the same (0.47 → 0.42). The remaining false alarms are mostly normal beats called S (2,081 of 2,323), so S is now the weak spot.
- Leakage check: the template uses only the beat waveforms and the record ID, never labels, and each patient's template comes from their own beats.
- **Caveats for the report:**
  - The idea came from looking at DS2 errors (patients 214 and 234) after the official test. The config was still chosen on DS1 CV with a rule committed before running, but DS2 has now influenced a design decision, so 0.705 is a follow-up result, not a clean held-out one. v0.4.0's 0.521 stays the official number.
  - The median is taken over the whole recording, future beats included. That's fine for analysing a finished Holter recording; live monitoring would need a running median.

## Known gaps / next steps

- Single seed, no confidence intervals. Run 3–5 seeds and report mean ± std.
- The intra-patient CNN is undertrained (0.72 vs 0.91 for kNN). Try more epochs and an LR schedule.
- No hyperparameter tuning yet (SVM C/gamma, k, CNN size). Tune on the validation patients only.
- Feature importance for the "which metrics matter" question: an ablation (drop the RR features, drop the morphology features) or permutation importance on DS2.
- Optional, from the proposal: genetic-algorithm feature selection.
