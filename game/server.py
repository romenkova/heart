"""Human vs CNN game server. The answers stay here, so the browser can't peek at them."""
import json
import random
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ecg.data import RESULTS

GAME = json.loads((RESULTS / "game.json").read_text())
ROUNDS = {r["id"]: r for r in GAME["rounds"]}
GAME_ORDER = ["easy", "easy", "easy", "normal", "mixed", "mixed", "hard", "normal", "hard", "hard"]

app = FastAPI(title="Beat the CNN")


class Picks(BaseModel):
    picks: list[int]


def score(picks, truth):
    hits = len(picks & truth)
    false_alarms = len(picks - truth)
    return {"hits": hits, "misses": len(truth - picks), "false_alarms": false_alarms,
            "points": hits - false_alarms}


@app.get("/api/tutorial")
def tutorial():
    return {"fs": GAME["fs"], "strips": GAME["tutorial"]}


@app.get("/api/game")
def new_game():
    by_tier = {}
    for r in GAME["rounds"]:
        by_tier.setdefault(r["tier"], []).append(r)
    chosen = {name: random.sample(by_tier[name], GAME_ORDER.count(name)) for name in set(GAME_ORDER)}
    rounds = [chosen[name].pop() for name in GAME_ORDER]
    return {
        "fs": GAME["fs"],
        "rounds": [{"id": r["id"], "signal": r["signal"], "beats": [b["t"] for b in r["beats"]]}
                   for r in rounds],
    }


@app.post("/api/rounds/{round_id}/check")
def check(round_id: str, body: Picks):
    r = ROUNDS.get(round_id)
    if r is None:
        raise HTTPException(404, "Unknown round")
    truth = {i for i, b in enumerate(r["beats"]) if b["true"] != "N"}
    cnn = {i for i, b in enumerate(r["beats"]) if b["cnn"] != "N"}
    return {
        "types": [b["true"] for b in r["beats"]],
        "cnn_picks": sorted(cnn),
        "you": score(set(body.picks), truth),
        "cnn": score(cnn, truth),
        "patient": r["record"],
    }


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
