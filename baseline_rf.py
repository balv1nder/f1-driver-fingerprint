#!/usr/bin/env python3
"""
Classical baseline in the spirit of Enev et al. (2016): hand-made summary statistics
for every lap, fed to a random forest. Uses exactly the same splits as train.py.

  python baseline_rf.py                       # held-out weekends
  python baseline_rf.py --split track
  python baseline_rf.py --channels speed throttle brake
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import DEFAULT_CHANNELS, RUNS, evaluate, load_dataset, make_split, normalise, save_run


def features(Z: np.ndarray, use: list) -> np.ndarray:
    """Per channel: mean, std, 10/50/90th percentile, and the mean over 10 equal parts of the lap.
    Plus counts of brake applications and gear changes when those channels are used."""
    f = [Z.mean(2), Z.std(2), *np.percentile(Z, [10, 50, 90], axis=2)]
    f.append(Z.reshape(Z.shape[0], Z.shape[1], 10, -1).mean(3).reshape(Z.shape[0], -1))
    if "brake" in use:
        b = Z[:, use.index("brake")] > 0.5
        f.append((np.diff(b.astype(int), axis=1) == 1).sum(1, keepdims=True))
    if "n_gear" in use:
        g = np.round(Z[:, use.index("n_gear")] * 8)
        f.append((np.diff(g, axis=1) != 0).sum(1, keepdims=True))
    return np.concatenate(f, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="weekend", choices=["weekend", "track", "within"])
    ap.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS)
    ap.add_argument("--min-laps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--L", type=int, default=300)
    ap.add_argument("--trees", type=int, default=500)
    args = ap.parse_args()
    name = f"rf_{args.split}_{'-'.join(args.channels)}_s{args.seed}"

    X, channels, meta = load_dataset(args.L)
    split = make_split(meta, args.split, seed=args.seed, min_laps=args.min_laps)
    classes = sorted(meta.loc[split == "train", "driver"].unique())
    cls = {d: i for i, d in enumerate(classes)}
    F = features(normalise(X, channels, args.channels), args.channels)
    y = meta.driver.map(cls).fillna(-1).astype(int).values
    tr = np.where(split.isin(["train", "val"]).values)[0]
    rf = RandomForestClassifier(n_estimators=args.trees, n_jobs=-1, random_state=args.seed, min_samples_leaf=2)
    rf.fit(F[tr], y[tr])
    metrics, frames = {"features": int(F.shape[1])}, []
    for part in ["test", "test_other"]:
        ix = np.where(split.values == part)[0]
        if not len(ix):
            continue
        p = rf.predict_proba(F[ix])
        m = evaluate(y[ix], p.argmax(1), p, classes, meta.iloc[ix]); metrics[part] = m
        f = meta.iloc[ix].copy(); f["part"] = part; f["pred"] = np.array(classes)[p.argmax(1)]; f["confidence"] = p.max(1)
        frames.append(f)
        print(f"{part}: accuracy {m['accuracy']:.3f} (chance {m['chance']:.3f}), macro-F1 {m['macro_f1']:.3f}, "
              f"team right {m['team_accuracy']:.3f}, errors that are the teammate {m['errors_that_are_teammate']:.3f}")
    save_run(RUNS / name, {**vars(args), "model": "rf", "classes": classes, "name": name}, metrics,
             pd.concat(frames, ignore_index=True))
    print(f"saved to runs/{name}")


if __name__ == "__main__":
    main()
