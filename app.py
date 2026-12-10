"""Streamlit demo: the final models on unseen (DS2) patients. Run ecg.run, ecg.final and ecg.followup first."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ecg.data import CLASSES, DS2, FS, RESULTS, load_record

WINDOW_S = 10

BEAT_NAMES = {
    "N": "Normal",
    "S": "Early beat, upper heart (S)",
    "V": "Early beat, lower heart (V)",
    "F": "Fusion beat (F)",
}
BEAT_HELP = {
    "N": "A regular heartbeat.",
    "S": "Fires too early from the upper chambers. Looks almost normal, so it gives itself away by timing.",
    "V": "Fires too early from the lower chambers. Usually wide and oddly shaped.",
    "F": "A normal beat and a V beat colliding. Rare and hard to spot.",
}
COLORS = {"N": "#4C78A8", "S": "#F58518", "V": "#E45756", "F": "#54A24B"}

MODEL_NAMES = {
    "CNN+RR template": "Neural network, adapted to each patient (follow-up)",
    "kNN k=1": "Nearest neighbour",
    "SVM C=0.03": "Support vector machine",
    "CNN context": "Neural network (sees the signal around the beat)",
    "CNN+RR 1 beat": "Neural network (beat shape + timing)",
}
MODEL_HELP = {
    "CNN+RR template": "Like the timing network, but each beat is compared with this patient's own typical beat, "
                       "so an unusual-but-normal heart doesn't set off alarms. Added after the official test.",
    "kNN k=1": "Finds the single most similar beat it has seen before and copies its label.",
    "SVM C=0.03": "Learns a boundary between beat types from hand-picked measurements (timing, shape).",
    "CNN context": "Learns its own patterns from the beat and the second before and after it, "
                   "so it can notice when a beat comes early.",
    "CNN+RR 1 beat": "Learns its own patterns from the beat's shape, and is also told how early or late it came.",
}
# The first version's untuned models: the only run with scores on patients the models learned from.
FIRST_VERSION_NAMES = {
    "kNN": "Nearest neighbours",
    "SVM": "Support vector machine",
    "CNN": "Neural network (shape only)",
    "CNN+RR": "Neural network (shape + timing)",
}

st.set_page_config(page_title="Irregular heartbeats in new patients", layout="wide")


@st.cache_data
def load_results():
    final = pd.concat([pd.read_csv(RESULTS / "final_metrics.csv"), pd.read_csv(RESULTS / "followup_metrics.csv")])
    final = final.groupby(["model", "class"], as_index=False)[["sensitivity", "precision", "f1"]].mean()
    predictions = pd.concat([pd.read_csv(RESULTS / "final_predictions.csv"),
                             pd.read_csv(RESULTS / "followup_predictions.csv")])
    return predictions, final, pd.read_csv(RESULTS / "metrics.csv")


@st.cache_data
def load_signal(record):
    signal, _, _ = load_record(record)
    return signal


def pct(x):
    return f"{x:.0%}"


predictions, final_metrics, first_metrics = load_results()
truth = predictions[predictions.model == predictions.model.iloc[0]]
irregular_counts = truth[truth.true != "N"].groupby("record").size()

st.title("Can a computer spot irregular heartbeats in someone it has never seen?")
st.markdown(
    "An **ECG** records the heart's electrical activity: each spike is one heartbeat. "
    "Some beats are irregular, and doctors have to find them among thousands of normal ones. "
    "These models learned from 22 patients and are now tested on **22 different patients they have never seen**. "
    "Pick a patient and a model on the left."
)

with st.sidebar:
    st.header("Choose")
    record = st.selectbox(
        "Patient",
        DS2,
        format_func=lambda r: f"Patient {r}  ({irregular_counts.get(r, 0)} irregular beats)",
    )
    model = st.selectbox("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    st.caption(MODEL_HELP[model])

    st.header("Beat types")
    for cls in CLASSES:
        st.markdown(f"<span style='color:{COLORS[cls]}'>●</span> **{BEAT_NAMES[cls]}**: {BEAT_HELP[cls]}",
                    unsafe_allow_html=True)

signal = load_signal(record)
beats = predictions[(predictions.record == record) & (predictions.model == model)]
correct = beats.true == beats.pred
irregular = beats[beats.true != "N"]

st.header(f"Patient {record}, checked by: {MODEL_NAMES[model]}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Heartbeats in recording", f"{len(beats):,}")
c2.metric("Labelled correctly", pct(correct.mean()))
c3.metric("Irregular beats found", f"{(irregular.true == irregular.pred).sum()} of {len(irregular)}")
c4.metric("False alarms", f"{((beats.true == 'N') & (beats.pred != 'N')).sum()}",
          help="Normal beats the model flagged as irregular.")

# Mistakes as start-of-window seconds, so the button can jump between them.
mistake_starts = sorted({int(s // FS) for s in beats[~correct]["sample"]})
last_start = len(signal) // FS - WINDOW_S
if "start" not in st.session_state or st.session_state.get("record") != (record, model):
    st.session_state.start = 0
    st.session_state.record = (record, model)


def jump_to_next_mistake():
    later = [s for s in mistake_starts if s > st.session_state.start + 1]
    target = later[0] if later else mistake_starts[0]
    st.session_state.start = min(max(target - 2, 0), last_start)


st.subheader("The recording")
left, right = st.columns([4, 1])
with left:
    st.slider("Move through the recording (seconds)", 0, last_start, key="start")
with right:
    st.write("")
    st.button("Jump to next mistake", on_click=jump_to_next_mistake, disabled=not mistake_starts)

lo, hi = st.session_state.start * FS, (st.session_state.start + WINDOW_S) * FS
shown = beats[(beats["sample"] >= lo) & (beats["sample"] < hi)]

fig = go.Figure()
fig.add_scatter(x=[i / FS for i in range(lo, hi)], y=signal[lo:hi], mode="lines",
                line={"color": "#aaa", "width": 1}, name="ECG signal", hoverinfo="skip")
for cls in CLASSES:
    for is_correct in (True, False):
        part = shown[(shown.pred == cls) & ((shown.pred == shown.true) == is_correct)]
        if part.empty:
            continue
        fig.add_scatter(
            x=part["sample"] / FS, y=signal[part["sample"]], mode="markers",
            marker={"color": COLORS[cls], "size": 11, "symbol": "circle" if is_correct else "x",
                    "line": {"width": 1, "color": "white"}},
            name=f"Said {BEAT_NAMES[cls]}" + (" ✓" if is_correct else " ✗ wrong"),
            text=[f"Model said: {BEAT_NAMES[p]}<br>Actually: {BEAT_NAMES[t]}"
                  for p, t in zip(part.pred, part.true)],
            hovertemplate="%{text}<extra></extra>",
        )
fig.update_layout(xaxis_title="time (seconds)", yaxis_title="signal (mV)", height=400,
                  margin={"t": 10}, legend={"orientation": "h", "y": -0.25})
st.plotly_chart(fig, width="stretch")
st.caption("Each dot is one heartbeat, coloured by what the model thinks it is. "
           "● = model was right, ✗ = model was wrong. Hover a dot for details.")

st.subheader("How did it do on this patient?")
rows = []
for cls in CLASSES:
    real = beats[beats.true == cls]
    if real.empty:
        continue
    rows.append({
        "Beat type": BEAT_NAMES[cls],
        "Really in recording": len(real),
        "Model got right": int((real.pred == cls).sum()),
        "Missed": int((real.pred != cls).sum()),
        "Wrongly called this": int(((beats.pred == cls) & (beats.true != cls)).sum()),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("“Wrongly called this” = beats of another type that the model mislabelled as this one.")

st.subheader("How does it do across all 22 new patients?")
overall = final_metrics[(final_metrics.model == model) & (final_metrics["class"] != "macro")]
st.dataframe(pd.DataFrame({
    "Beat type": overall["class"].map(BEAT_NAMES),
    "Finds this many of them": overall["sensitivity"].map(pct),
    "When it says this type, it's right": overall["precision"].map(pct),
}), hide_index=True, width="stretch")
st.caption("The neural networks were trained 3 times; these numbers are the average. "
           "The recording above shows the first of the 3.")

st.subheader("Which model is best on new patients?")
final_macro = final_metrics[final_metrics["class"] == "macro"].set_index("model")["f1"].reindex(list(MODEL_NAMES))
ranking = go.Figure()
ranking.add_bar(x=[MODEL_NAMES[m] for m in final_macro.index], y=final_macro, marker_color="#3182bd",
                text=final_macro.map(pct), textposition="outside")
ranking.update_layout(yaxis={"title": "score", "tickformat": ".0%", "range": [0, 1.05]},
                      height=340, margin={"t": 10})
st.plotly_chart(ranking, width="stretch")
st.caption("Score = how well a model handles all four beat types, averaged (macro F1). "
           "The patient-adapted network was added after the official test, so it's a follow-up result; "
           "among the officially tested models, the timing network wins.")

st.subheader("The big question: does it work on new patients?")
macro = first_metrics[first_metrics["class"] == "macro"].pivot(index="model", columns="protocol", values="f1")
macro = macro.reindex(list(FIRST_VERSION_NAMES))
names = [FIRST_VERSION_NAMES[m] for m in macro.index]
bars = go.Figure()
bars.add_bar(x=names, y=macro["intra"], name="Patients it learned from", marker_color="#9ecae1",
             text=macro["intra"].map(pct), textposition="outside")
bars.add_bar(x=names, y=macro["inter"], name="New patients", marker_color="#3182bd",
             text=macro["inter"].map(pct), textposition="outside")
bars.update_layout(barmode="group", yaxis={"title": "score", "tickformat": ".0%", "range": [0, 1.05]},
                   height=380, margin={"t": 10}, legend={"orientation": "h", "y": -0.2})
st.plotly_chart(bars, width="stretch")
st.caption("From the first, untuned version of the models, the only run tested on both groups. "
           "Every model looks good on patients it has already seen and drops a lot on new ones. "
           "That gap is the whole point of this project.")
