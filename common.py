"""Shared pieces: loading the lap dataset, train/val/test splits, normalisation and metrics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "runs"
ALL_CHANNELS = ["speed", "throttle", "brake", "n_gear", "rpm", "drs"]
DEFAULT_CHANNELS = ["speed", "throttle", "brake", "n_gear", "rpm"]
SCALE = {"speed": 350.0, "throttle": 100.0, "brake": 1.0, "n_gear": 8.0, "rpm": 13000.0, "drs": 1.0}
RACE_SESSIONS = ["R", "S"]
# the same team under different names across 2023-2026
CANON_TEAM = {"Alfa Romeo": "Sauber", "Kick Sauber": "Sauber", "Audi": "Sauber",
              "AlphaTauri": "Racing Bulls", "RB": "Racing Bulls", "Racing Bulls": "Racing Bulls"}


def canon(team):
    return CANON_TEAM.get(team, team)


def transfers(meta: pd.DataFrame, min_laps: int = 300) -> dict:
    """Drivers who moved to a different team: {driver: (old team(s), new team)}.
    Needs >= min_laps race laps in each. The new team is the one they joined last."""
    r = meta[meta.session.isin(RACE_SESSIONS)].assign(t=meta.team.map(canon))
    g = r.groupby(["driver", "t"]).agg(n=("year", "size"), first=("year", "min")).reset_index()
    g = g[g.n >= min_laps]
    out = {}
    for d, x in g.groupby("driver"):
        if len(x) > 1:
            x = x.sort_values("first")
            if x["first"].iloc[-1] > x["first"].iloc[0]:
                out[d] = (list(x.t.iloc[:-1]), x.t.iloc[-1])
    return out


def load_dataset(L: int = 300):
    d = np.load(PROCESSED / f"laps_L{L}.npz")
    meta = pd.read_parquet(PROCESSED / "laps_meta.parquet")
    return d["X"], [str(c) for c in d["channels"]], meta


def _rank(name: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) for a weekend/circuit name."""
    h = hashlib.md5(f"{seed}:{name}".encode()).hexdigest()
    return int(h[:8], 16) / 16**8


def make_split(meta: pd.DataFrame, kind: str = "weekend", seed: int = 0,
               test_frac: float = 0.2, val_frac: float = 0.1,
               train_sessions=RACE_SESSIONS, min_laps: int = 200) -> pd.Series:
    """Return a Series with 'train' / 'val' / 'test' / 'drop' for every lap.

    weekend : whole race weekends are held out (laps of one race never appear in both train and test)
    track   : whole circuits are held out, so test tracks were never seen in training
    within  : first half of each race -> train, second half -> test (ONLY for debugging; it leaks)
    transfer: like weekend, but every lap a driver did for the team they moved to is held out
              ('test_transfer'): the model only ever sees them in their old car
    """
    split = pd.Series("drop", index=meta.index)
    race = meta.session.isin(train_sessions)
    if kind == "within":
        half = meta.lap_number.where(race).groupby(meta.weekend).transform("median")
        split[race & (meta.lap_number <= half)] = "train"
        split[race & (meta.lap_number > half)] = "test"
        tr = split[split == "train"].index
        split[tr[meta.loc[tr, "lap_number"] % 10 == 0]] = "val"
    else:
        key = meta.circuit.astype(str) if kind == "track" else meta.weekend
        r = key.map(lambda k: _rank(k, seed))
        if kind in ("weekend", "transfer"):
            split[r < test_frac] = "test"
            split[(r >= test_frac) & (r < test_frac + val_frac)] = "val"
            split[r >= test_frac + val_frac] = "train"
        elif kind == "track":
            split[r < test_frac] = "test"
            wr = meta.weekend.map(lambda k: _rank("val" + k, seed))
            split[(r >= test_frac) & (wr < val_frac)] = "val"
            split[(r >= test_frac) & (wr >= val_frac)] = "train"
        else:
            raise ValueError(kind)
        # train/val use race laps only; test keeps every session of the held-out weekends
        split[(split.isin(["train", "val"])) & ~race] = "drop"
        split[(split == "test") & ~race] = "test_other"
        if kind == "transfer":
            for d, (old, new) in transfers(meta).items():
                m = (meta.driver == d) & (meta.team.map(canon) == new)
                split[m & race] = "test_transfer"
                split[m & ~race] = "drop"
    # only drivers with enough training laps are classes
    counts = meta[split == "train"].driver.value_counts()
    keep = set(counts[counts >= min_laps].index)
    split[~meta.driver.isin(keep)] = "drop"
    return split


def normalise(X: np.ndarray, channels: list, use: list, meta: pd.DataFrame = None,
              track_norm: bool = False) -> np.ndarray:
    idx = [channels.index(c) for c in use]
    Z = X[:, idx].astype(np.float32)
    Z /= np.array([SCALE[c] for c in use], dtype=np.float32)[None, :, None]
    if track_norm:
        # subtract the average lap of each weekend+session (all drivers), leaving how a lap differs
        # from the typical lap there. Uses no driver labels.
        for _, ix in meta.groupby(["weekend", "session"]).indices.items():
            Z[ix] -= Z[ix].mean(axis=0, keepdims=True)
    return Z


def evaluate(y_true, y_pred, proba, classes, meta_test: pd.DataFrame) -> dict:
    """Accuracy, macro-F1, top-3 and the driver-vs-car diagnostics."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    top3 = np.argsort(-proba, axis=1)[:, :3]
    true_d, pred_d = np.array(classes)[y_true], np.array(classes)[y_pred]
    same_team = same_team_as_predicted(meta_test, pred_d)
    wrong = y_true != y_pred
    per_driver = (pd.DataFrame({"driver": true_d, "ok": ~wrong}).groupby("driver").ok.mean().round(3).to_dict())
    return {
        "n_test": int(len(y_true)),
        "n_classes": len(classes),
        "chance": round(1 / len(classes), 4),
        "accuracy": round(float((~wrong).mean()), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "top3_accuracy": round(float((top3 == y_true[:, None]).any(1).mean()), 4),
        "team_accuracy": round(float(same_team.mean()), 4),
        "errors_that_are_teammate": round(float(same_team[wrong].mean()), 4) if wrong.any() else 0.0,
        "per_driver_accuracy": per_driver,
    }


def same_team_as_predicted(meta_rows: pd.DataFrame, pred) -> np.ndarray:
    """True where the predicted driver drove for the lap's team in that same season.
    (Drivers change teams and teams change names between seasons, so this is checked per year.)"""
    full = pd.read_parquet(PROCESSED / "laps_meta.parquet", columns=["year", "driver", "team"])
    team_of = full.groupby(["year", "driver"]).team.agg(lambda s: s.mode().iloc[0]).to_dict()
    return np.array([team_of.get((y, p)) == t for y, p, t in zip(meta_rows.year.values, pred, meta_rows.team.values)])


def save_run(out: Path, config: dict, metrics: dict, preds: pd.DataFrame):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    preds.to_parquet(out / "preds.parquet", index=False)
