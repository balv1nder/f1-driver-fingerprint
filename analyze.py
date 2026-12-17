#!/usr/bin/env python3
"""
Figures and tables for the report.

  python analyze.py runs/<run_name>              # confusion matrix, per-driver accuracy, saliency maps
  python analyze.py --compare                    # results table of every run in runs/ -> results.md

Figures go to runs/<run_name>/figures/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import PROCESSED, RUNS, load_dataset, make_split, normalise, same_team_as_predicted

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def driver_order(preds):
    team = preds.groupby("driver").team.agg(lambda s: s.mode().iloc[0])
    return team.sort_values().index.tolist(), team


def plot_confusion(preds, out):
    order, team = driver_order(preds)
    cm = confusion_matrix(preds.driver, preds.pred, labels=order, normalize="true")
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=90); ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("predicted driver"); ax.set_ylabel("true driver")
    # outline teammate blocks
    teams = team[order].values
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and teams[j + 1] == teams[i]:
            j += 1
        ax.add_patch(plt.Rectangle((i - .5, i - .5), j - i + 1, j - i + 1, fill=False, ec="tab:red", lw=1))
        i = j + 1
    fig.colorbar(im, ax=ax, fraction=0.04, label="share of the driver's laps")
    ax.set_title("Confusion matrix (rows sum to 1, red boxes = teammates)")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png"); plt.close(fig)


def plot_per_driver(preds, out):
    acc = preds.assign(ok=preds.driver == preds.pred).groupby("driver").ok.mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(acc.index, acc.values, color="0.35")
    ax.axhline(1 / preds.driver.nunique(), color="tab:red", ls="--", lw=1, label="chance")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.tick_params(axis="x", rotation=90); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "per_driver_accuracy.png"); plt.close(fig)


def saliency(run: Path, out: Path, n_drivers: int = 6):
    import torch
    from models import build
    ckpt = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    X, channels, meta = load_dataset(cfg["L"])
    split = make_split(meta, cfg["split"], seed=cfg["seed"], min_laps=cfg["min_laps"])
    classes = cfg["classes"]; cls = {d: i for i, d in enumerate(classes)}
    model = build(cfg["model"], len(cfg["channels"]), len(classes), cfg["L"])
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    Z = normalise(X, channels, cfg["channels"], meta, cfg["track_norm"])
    ix = np.where((split.values == "test") & meta.driver.isin(classes).values)[0]
    # keep it light: every lap of the busiest test circuit + a random sample of the rest (max ~4000 laps)
    busiest = meta.circuit.values[ix]
    busiest = pd.Series(busiest).value_counts().index[0]
    rng = np.random.default_rng(0)
    rest = ix[meta.circuit.values[ix] != busiest]
    ix = np.sort(np.concatenate([ix[meta.circuit.values[ix] == busiest],
                                 rng.choice(rest, min(len(rest), 3000), replace=False)]))
    y = meta.driver.map(cls).values[ix].astype(np.int64)
    sal_parts, pred_parts = [], []
    for i in range(0, len(ix), 256):                  # small batches so memory stays low
        x = torch.from_numpy(Z[ix[i:i + 256]]).requires_grad_(True)
        logits = model(x)
        logits.gather(1, torch.from_numpy(y[i:i + 256])[:, None]).sum().backward()
        sal_parts.append((x.grad * x).abs().detach().numpy())   # gradient x input, [n, C, L]
        pred_parts.append(logits.argmax(1).detach().numpy())
    sal = np.concatenate(sal_parts)
    ok = np.concatenate(pred_parts) == y
    sub = meta.iloc[ix].assign(ok=ok)
    print(f"saliency computed for {len(ix)} test laps")

    # 1) which channel and which part of the lap matter, overall
    per_ch = sal[ok].mean(axis=(0, 2)); per_ch /= per_ch.sum()
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [1, 2.4]})
    axs[0].bar(cfg["channels"], per_ch, color="0.35"); axs[0].set_title("share of saliency per channel")
    axs[0].tick_params(axis="x", rotation=45)
    prof = sal[ok].sum(1).mean(0)
    axs[1].plot(np.linspace(0, 1, len(prof)), prof / prof.max(), color="k", lw=1)
    axs[1].set_xlabel("fraction of lap distance"); axs[1].set_title("saliency along the lap (all test laps)")
    fig.tight_layout(); fig.savefig(out / "saliency_overview.png"); plt.close(fig)

    # 2) on the track map, for the test circuit with the most laps
    tracks = pd.read_parquet(PROCESSED / "track_maps.parquet")
    circuit = busiest
    year = sub[(sub.circuit == circuit)].year.mode().iloc[0]
    tm = tracks[(tracks.circuit == circuit) & (tracks.year == year)].sort_values("i")
    if tm.empty:
        return
    drivers = sub[(sub.circuit == circuit) & sub.ok].driver.value_counts().index[:n_drivers]
    fig, axs = plt.subplots(2, int(np.ceil(len(drivers) / 2)), figsize=(10, 6))
    for ax, d in zip(axs.flat, drivers):
        m = (sub.circuit == circuit).values & (sub.driver == d).values & sub.ok.values
        s = sal[m].sum(1).mean(0); s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        ax.plot(tm.x, tm.y, color="0.85", lw=4, zorder=1)
        sc = ax.scatter(tm.x, tm.y, c=s, cmap="Reds", s=8, zorder=2)
        ax.set_title(f"{d} ({m.sum()} laps)"); ax.set_aspect("equal"); ax.axis("off")
    for ax in list(axs.flat)[len(drivers):]:
        ax.axis("off")
    fig.suptitle(f"Where the model looks: {circuit} {year} (darker = more important)")
    fig.tight_layout(); fig.savefig(out / f"saliency_track_{circuit}.png"); plt.close(fig)


def compare():
    rows = []
    for m in sorted(RUNS.glob("*/metrics.json")):
        cfg = json.loads((m.parent / "config.json").read_text()); met = json.loads(m.read_text())
        for part in ["test", "test_other", "test_transfer"]:
            if part in met:
                t = met[part]
                pr = pd.read_parquet(m.parent / "preds.parquet"); pr = pr[pr.part == part]
                st = same_team_as_predicted(pr, pr.pred.values); wrong = (pr.pred != pr.driver).values
                t["team_accuracy"] = round(float(st.mean()), 4)
                t["errors_that_are_teammate"] = round(float(st[wrong].mean()), 4) if wrong.any() else 0.0
                rows.append({"run": m.parent.name, "model": cfg.get("model"), "split": cfg.get("split"),
                             "channels": "+".join(cfg.get("channels", [])), "track_norm": cfg.get("track_norm", False),
                             "test set": {"test": "races", "test_other": "other sessions", "test_transfer": "new team (transfers)"}[part],
                             "drivers": t["n_classes"], "laps": t["n_test"], "chance": t["chance"],
                             "accuracy": t["accuracy"], "macro_f1": t["macro_f1"], "top3": t["top3_accuracy"],
                             "team_acc": t["team_accuracy"], "errors_teammate": t["errors_that_are_teammate"]})
    df = pd.DataFrame(rows)
    (RUNS.parent / "results.md").write_text(df.to_markdown(index=False) if len(df) else "no runs yet")
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare or not args.run:
        return compare()
    run = Path(args.run).resolve()
    out = run / "figures"; out.mkdir(exist_ok=True)
    preds = pd.read_parquet(run / "preds.parquet")
    preds = preds[preds.part == "test"]
    plot_confusion(preds, out); plot_per_driver(preds, out)
    if (run / "model.pt").exists():
        saliency(run, out)
    print(f"figures in {out.relative_to(RUNS.parent)}")


if __name__ == "__main__":
    main()
