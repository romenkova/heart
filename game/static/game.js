const ROUNDS_PER_GAME = 10;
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
  const game = await api("/api/game");
  state.fs = game.fs;
  state.rounds = game.rounds;
  state.index = 0;
  state.totals = { you: 0, cnn: 0 };
  state.history = [];
  show("play");
  startRound();
}

function startRound() {
  state.picks = new Set();
  state.hover = null;
  state.result = null;
  $("round-label").textContent = `Strip ${state.index + 1} of ${ROUNDS_PER_GAME}`;
  $("prompt").textContent = "Click the beats that look irregular (the dots above each beat), then lock in.";
  $("lock").hidden = false;
  $("next").hidden = true;
  $("legend").hidden = true;
  updateScores();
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
  return `${who}: ${s.hits} caught, ${s.misses} missed, ${s.false_alarms} false alarm${s.false_alarms === 1 ? "" : "s"} (${sign}${s.points})`;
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
  $("prompt").textContent = `${lead}${describe("You", you)}. ${describe("CNN", cnn)}.`;
  $("lock").hidden = true;
  $("next").hidden = false;
  $("next").textContent = state.index + 1 < ROUNDS_PER_GAME ? "Next strip" : "See final score";
  $("legend").hidden = false;
  updateScores();
  drawBoard();
}

function nextRound() {
  state.index += 1;
  if (state.index < ROUNDS_PER_GAME) startRound(); else showFinal();
}

function updateScores() {
  $("score-you").textContent = state.totals.you;
  $("score-cnn").textContent = state.totals.cnn;
}

function showFinal() {
  const { you, cnn } = state.totals;
  $("verdict").textContent = you > cnn ? "You beat the CNN!" : you < cnn ? "The CNN wins this time." : "It's a tie.";
  $("final-you").textContent = you;
  $("final-cnn").textContent = cnn;

  const sum = (who, key) => state.history.reduce((acc, h) => acc + h[who][key], 0);
  const rows = [["You", "you"], ["CNN", "cnn"]].map(([label, who]) =>
    `<tr><td>${label}</td><td>${sum(who, "hits")}</td><td>${sum(who, "misses")}</td><td>${sum(who, "false_alarms")}</td></tr>`);
  $("summary").querySelector("tbody").innerHTML = rows.join("");
  show("final");
}

// ---------- wiring ----------

$("to-tutorial").addEventListener("click", showTutorial);
$("skip-tutorial").addEventListener("click", startGame);
$("start").addEventListener("click", startGame);
$("lock").addEventListener("click", lockIn);
$("next").addEventListener("click", nextRound);
$("again").addEventListener("click", startGame);
$("board").addEventListener("mousemove", onBoardMove);
$("board").addEventListener("click", onBoardClick);

window.addEventListener("resize", () => {
  if (!$("play").hidden) drawBoard();
  if (!$("tutorial").hidden && state.tutorial) drawTutorial();
});
