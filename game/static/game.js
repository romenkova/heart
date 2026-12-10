const LEFT = 56;
const RAIL = 30;
const LANE = 30;
const CLICK_RADIUS_S = 0.35;

const COLORS = {
  ink: "#222", muted: "#9a918d", accent: "#c0392b",
  minor: "#f6d9d4", major: "#eab3aa",
  hit: "#1e8e4e", miss: "#e08a00", false: "#c0392b",
  S: "#e08a00", V: "#c0392b", F: "#6c4fb3",
};

const $ = (id) => document.getElementById(id);

const state = {
  fs: 0,
  rounds: [],
  index: 0,
  picks: new Set(),
  hover: null,
  result: null,
  totals: { you: 0, cnn: 0 },
  history: [],
  tutorial: null,
  length: 10,
  record: { you: 0, cnn: 0 },
};

async function api(path, body) {
  const options = body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(`${path} failed: ${res.status}`);
  return res.json();
}

function show(id) {
  for (const section of document.querySelectorAll("main > section")) {
    section.hidden = section.id !== id;
  }
  window.scrollTo({ top: 0 });
}

// ---------- drawing ----------

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

// lanes: [{label, marks: [{i, kind}]}]; bands: [{i, type}]; rail: {picks, hover} or null
function drawStrip(canvas, { signal, fs, beats }, { lanes = [], laneSpace = 0, bands = [], rail = null } = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const seconds = signal.length / fs;
  const x0 = LEFT;
  const x1 = w - 12;
  const top = RAIL;
  const bottom = h - laneSpace * LANE - 8;
  const xOf = (t) => x0 + (t / seconds) * (x1 - x0);

  let lo = Math.min(...signal);
  let hi = Math.max(...signal);
  const minSpan = 1.5;
  if (hi - lo < minSpan) {
    const mid = (hi + lo) / 2;
    lo = mid - minSpan / 2;
    hi = mid + minSpan / 2;
  }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  const yOf = (v) => bottom - ((v - lo) / (hi - lo)) * (bottom - top);

  // ECG paper: small squares 0.04 s / 0.1 mV, big squares 0.2 s / 0.5 mV.
  ctx.lineWidth = 1;
  for (let i = 0; i * 0.04 <= seconds; i++) {
    ctx.strokeStyle = i % 5 === 0 ? COLORS.major : COLORS.minor;
    const x = Math.round(xOf(i * 0.04)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
  }
  for (let i = Math.ceil(lo / 0.1); i * 0.1 <= hi; i++) {
    ctx.strokeStyle = i % 5 === 0 ? COLORS.major : COLORS.minor;
    const y = Math.round(yOf(i * 0.1)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
  }

  for (const band of bands) {
    const x = xOf(beats[band.i]);
    const half = Math.max(10, xOf(0.15) - x0);
    ctx.fillStyle = COLORS[band.type] + "33";
    ctx.fillRect(x - half, top, half * 2, bottom - top);
    drawChip(ctx, x, top / 2, band.type);
  }

  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = "round";
  ctx.beginPath();
  signal.forEach((v, i) => {
    const x = xOf(i / fs);
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  if (rail) {
    beats.forEach((t, i) => {
      const x = xOf(t);
      const picked = rail.picks.has(i);
      ctx.beginPath();
      ctx.arc(x, top / 2, picked ? 8 : 6, 0, Math.PI * 2);
      if (picked) {
        ctx.fillStyle = COLORS.accent;
        ctx.fill();
      } else {
        ctx.lineWidth = 2;
        ctx.strokeStyle = rail.hover === i ? COLORS.ink : COLORS.muted;
        ctx.stroke();
      }
    });
  }

  lanes.forEach((lane, row) => {
    const y = bottom + 8 + row * LANE + LANE / 2;
    ctx.fillStyle = COLORS.ink;
    ctx.font = "600 14px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.fillText(lane.label, 8, y);
    ctx.strokeStyle = "#eee";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
    for (const mark of lane.marks) drawMark(ctx, xOf(beats[mark.i]), y, mark.kind);
  });

  return { xOf, seconds, x0, x1 };
}

function drawChip(ctx, x, y, type) {
  ctx.fillStyle = COLORS[type];
  ctx.beginPath();
  ctx.roundRect(x - 11, y - 10, 22, 20, 5);
  ctx.fill();
  ctx.fillStyle = "white";
  ctx.font = "700 13px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(type, x, y + 1);
  ctx.textAlign = "start";
}

function drawMark(ctx, x, y, kind) {
  ctx.lineWidth = 2.5;
  if (kind === "hit") {
    ctx.fillStyle = COLORS.hit;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fill();
  } else if (kind === "miss") {
    ctx.strokeStyle = COLORS.miss;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.stroke();
  } else {
    ctx.fillStyle = COLORS.false;
    ctx.beginPath();
    ctx.moveTo(x, y - 8); ctx.lineTo(x + 8, y); ctx.lineTo(x, y + 8); ctx.lineTo(x - 8, y);
    ctx.closePath(); ctx.fill();
  }
}

// ---------- tutorial ----------

async function showTutorial() {
  show("tutorial");
  if (!state.tutorial) state.tutorial = await api("/api/tutorial");
  drawTutorial();
}

function drawTutorial() {
  for (const strip of state.tutorial.strips) {
    const beats = strip.beats.map((b) => b.t);
    const bands = strip.beats
      .map((b, i) => ({ i, type: b.true }))
      .filter((b) => b.type !== "N");
    drawStrip($(`tutorial-${strip.type}`), { signal: strip.signal, fs: state.tutorial.fs, beats }, { bands });
  }
}

// ---------- game ----------

async function startGame() {
  const game = await api(`/api/game?rounds=${state.length}`);
  state.fs = game.fs;
  state.rounds = game.rounds;
  state.index = 0;
  state.totals = { you: 0, cnn: 0 };
  state.history = [];
  show("play");
  startRound();
}

function startRound() {
  $("board-scroll").scrollLeft = 0;
  state.picks = new Set();
  state.hover = null;
  state.result = null;
  $("round-label").textContent = `Strip ${state.index + 1} of ${state.rounds.length}`;
  $("prompt").textContent = "Tap the dot above each beat that looks irregular, then lock in.";
  $("lock").hidden = false;
  $("next").hidden = true;
  $("legend").hidden = true;
  updateScores();
  drawPips($("pips"), true);
  drawBoard();
}

function currentStrip() {
  const round = state.rounds[state.index];
  return { signal: round.signal, fs: state.fs, beats: round.beats };
}

function marksFor(picks, types) {
  const marks = [];
  types.forEach((type, i) => {
    const irregular = type !== "N";
    if (picks.has(i) && irregular) marks.push({ i, kind: "hit" });
    else if (picks.has(i)) marks.push({ i, kind: "false" });
    else if (irregular) marks.push({ i, kind: "miss" });
  });
  return marks;
}

function drawBoard() {
  const strip = currentStrip();
  drawMinimap();
  if (!state.result) {
    return drawStrip($("board"), strip, { laneSpace: 2, rail: { picks: state.picks, hover: state.hover } });
  }
  const { types, cnn_picks } = state.result;
  return drawStrip($("board"), strip, {
    laneSpace: 2,
    bands: types.map((type, i) => ({ i, type })).filter((b) => b.type !== "N"),
    lanes: [
      { label: "You", marks: marksFor(state.picks, types) },
      { label: "CNN", marks: marksFor(new Set(cnn_picks), types) },
    ],
  });
}

// ---------- phone scroller: overview bar under the strip ----------

function drawMinimap() {
  updateScroller();
  const canvas = $("minimap-canvas");
  if (canvas.offsetParent === null) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const { signal, fs, beats } = currentStrip();
  const seconds = signal.length / fs;
  const xOf = (t) => 6 + (t / seconds) * (w - 12);

  if (state.result) {
    state.result.types.forEach((type, i) => {
      if (type === "N") return;
      ctx.fillStyle = COLORS[type] + "44";
      ctx.fillRect(xOf(beats[i]) - 4, 0, 8, h);
    });
  }

  const lo = Math.min(...signal);
  const hi = Math.max(...signal);
  const yOf = (v) => h - 8 - ((v - lo) / (hi - lo || 1)) * (h - 18);
  const step = Math.max(1, Math.floor(signal.length / (w * 2)));
  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < signal.length; i += step) {
    if (i === 0) ctx.moveTo(xOf(i / fs), yOf(signal[i]));
    else ctx.lineTo(xOf(i / fs), yOf(signal[i]));
  }
  ctx.stroke();

  ctx.fillStyle = COLORS.accent;
  for (const i of state.picks) {
    ctx.beginPath(); ctx.arc(xOf(beats[i]), 5, 3, 0, Math.PI * 2); ctx.fill();
  }
}

function updateScroller() {
  const scroller = $("board-scroll");
  const max = scroller.scrollWidth - scroller.clientWidth;
  $("board-frame").classList.toggle("can-left", scroller.scrollLeft > 2);
  $("board-frame").classList.toggle("can-right", scroller.scrollLeft < max - 2);

  const box = $("minimap").clientWidth;
  const win = $("minimap-window");
  win.style.width = `${(scroller.clientWidth / scroller.scrollWidth) * box}px`;
  win.style.left = `${(scroller.scrollLeft / scroller.scrollWidth) * box}px`;
}

// Centre the visible part of the strip on where the finger is on the overview bar.
function scrollFromMinimap(event) {
  const scroller = $("board-scroll");
  const rect = $("minimap").getBoundingClientRect();
  const fraction = (event.clientX - rect.left) / rect.width;
  scroller.scrollLeft = fraction * scroller.scrollWidth - scroller.clientWidth / 2;
}

$("board-scroll").addEventListener("scroll", updateScroller, { passive: true });
$("minimap").addEventListener("pointerdown", (event) => {
  $("minimap").setPointerCapture(event.pointerId);
  scrollFromMinimap(event);
});
$("minimap").addEventListener("pointermove", (event) => {
  if ($("minimap").hasPointerCapture(event.pointerId)) scrollFromMinimap(event);
});

function beatAt(event) {
  const canvas = $("board");
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const { beats } = currentStrip();
  const { xOf } = drawBoard();
  let best = null;
  let bestDist = xOf(CLICK_RADIUS_S) - xOf(0);
  beats.forEach((t, i) => {
    const dist = Math.abs(xOf(t) - x);
    if (dist < bestDist) {
      best = i;
      bestDist = dist;
    }
  });
  return best;
}

function onBoardMove(event) {
  if (state.result) return;
  const hover = beatAt(event);
  if (hover !== state.hover) {
    state.hover = hover;
    drawBoard();
  }
}

function onBoardClick(event) {
  if (state.result) return;
  const i = beatAt(event);
  if (i === null) return;
  if (state.picks.has(i)) state.picks.delete(i); else state.picks.add(i);
  drawBoard();
}

function describe(who, s) {
  const sign = s.points > 0 ? "+" : "";
  const tone = s.points > 0 ? "good" : s.points < 0 ? "bad" : "";
  return `<b>${who}</b>: ${s.hits} caught, ${s.misses} missed, ${s.false_alarms} false alarm${s.false_alarms === 1 ? "" : "s"} <b class="${tone}">(${sign}${s.points})</b>`;
}

async function lockIn() {
  $("lock").disabled = true;
  const round = state.rounds[state.index];
  try {
    state.result = await api(`/api/rounds/${round.id}/check`, { picks: [...state.picks] });
  } finally {
    $("lock").disabled = false;
  }
  const { you, cnn, types } = state.result;
  state.totals.you += you.points;
  state.totals.cnn += cnn.points;
  state.history.push({ you, cnn });

  const nothingWrong = types.every((t) => t === "N");
  const lead = nothingWrong ? "Trick strip: every beat here was normal. " : "";
  $("prompt").innerHTML = `${lead}${describe("You", you)}. ${describe("CNN", cnn)}.`;
  $("lock").hidden = true;
  $("next").hidden = false;
  $("next").textContent = state.index + 1 < state.rounds.length ? "Next strip" : "See final score";
  $("legend").hidden = false;
  updateScores(true);
  drawPips($("pips"), false);
  drawBoard();
}

function nextRound() {
  state.index += 1;
  if (state.index < state.rounds.length) startRound(); else showFinal();
}

function setScore(el, value, animate) {
  const changed = el.textContent !== String(value);
  el.textContent = value;
  if (animate && changed) {
    el.classList.remove("bump");
    void el.offsetWidth; // restart the animation
    el.classList.add("bump");
  }
}

function updateScores(animate = false) {
  setScore($("score-you"), state.totals.you, animate);
  setScore($("score-cnn"), state.totals.cnn, animate);
}

// One pip per strip, coloured by who won it.
function drawPips(container, markCurrent) {
  container.innerHTML = "";
  for (let i = 0; i < state.rounds.length; i++) {
    const pip = document.createElement("span");
    pip.className = "pip";
    const h = state.history[i];
    if (h) pip.classList.add(h.you.points > h.cnn.points ? "you" : h.you.points < h.cnn.points ? "cnn" : "tie");
    else if (markCurrent && i === state.index) pip.classList.add("current");
    container.appendChild(pip);
  }
}

function updateRecord() {
  $("record-you").textContent = state.record.you;
  $("record-cnn").textContent = state.record.cnn;
}

function showFinal() {
  const { you, cnn } = state.totals;
  $("verdict").textContent = you > cnn ? "You beat the CNN!" : you < cnn ? "The CNN wins this time." : "It's a tie.";
  if (you > cnn) state.record.you += 1;
  if (you < cnn) state.record.cnn += 1;
  updateRecord();
  drawPips($("final-pips"), false);
  $("final-you").textContent = you;
  $("final-cnn").textContent = cnn;

  const sum = (who, key) => state.history.reduce((acc, h) => acc + h[who][key], 0);
  const rows = [["You", "you"], ["CNN", "cnn"]].map(([label, who]) =>
    `<tr><td>${label}</td><td>${sum(who, "hits")}</td><td>${sum(who, "misses")}</td><td>${sum(who, "false_alarms")}</td></tr>`);
  $("summary").querySelector("tbody").innerHTML = rows.join("");
  show("final");
}

// ---------- wiring ----------

function inGame() {
  return !$("play").hidden && state.result === null;
}

function navigate(target) {
  if (inGame() && state.index > 0 && !confirmLeave()) return;
  if (target === "tutorial") showTutorial();
  else {
    show("home");
    if (target === "about") $("about").scrollIntoView({ behavior: "smooth" });
  }
}

// Leaving mid-game drops the game; only ask once a strip has been played.
function confirmLeave() {
  return window.confirm("Leave this game? Your current score will be lost.");
}

for (const link of document.querySelectorAll("[data-nav]")) {
  link.addEventListener("click", (event) => {
    event.preventDefault();
    navigate(link.dataset.nav);
  });
}

for (const option of document.querySelectorAll(".segmented button")) {
  option.addEventListener("click", () => {
    state.length = Number(option.dataset.rounds);
    for (const other of document.querySelectorAll(".segmented button")) {
      other.setAttribute("aria-checked", String(other === option));
    }
  });
}

$("play-now").addEventListener("click", startGame);
$("to-tutorial").addEventListener("click", showTutorial);
$("start").addEventListener("click", startGame);
$("lock").addEventListener("click", lockIn);
$("next").addEventListener("click", nextRound);
$("again").addEventListener("click", startGame);
$("home-btn").addEventListener("click", () => show("home"));
$("board").addEventListener("mousemove", onBoardMove);
$("board").addEventListener("mouseleave", () => {
  if (state.hover === null || state.result) return;
  state.hover = null;
  drawBoard();
});
$("board").addEventListener("click", onBoardClick);

document.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || $("play").hidden || event.target.tagName === "BUTTON") return;
  event.preventDefault();
  if (!$("lock").hidden && !$("lock").disabled) lockIn();
  else if (!$("next").hidden) nextRound();
});

// ---------- home: stacking step cards on phones ----------

const phone = window.matchMedia("(max-width: 600px)");

// A card shrinks and dims as the next card slides over it.
function stackSteps() {
  const steps = [...document.querySelectorAll(".step")];
  steps.forEach((step, i) => {
    const next = steps[i + 1];
    let covered = 0;
    if (phone.matches && next && !$("home").hidden) {
      const top = step.getBoundingClientRect().top;
      const bottom = top + step.offsetHeight;
      covered = Math.min(1, Math.max(0, (bottom - next.getBoundingClientRect().top) / step.offsetHeight));
    }
    step.style.transform = covered ? `scale(${1 - 0.07 * covered})` : "";
    step.style.filter = covered ? `brightness(${1 - 0.06 * covered})` : "";
  });
}

let stackQueued = false;
window.addEventListener("scroll", () => {
  if (stackQueued) return;
  stackQueued = true;
  requestAnimationFrame(() => {
    stackQueued = false;
    stackSteps();
  });
}, { passive: true });
phone.addEventListener("change", stackSteps);

window.addEventListener("resize", () => {
  if (!$("play").hidden) drawBoard();
  if (!$("tutorial").hidden && state.tutorial) drawTutorial();
});
