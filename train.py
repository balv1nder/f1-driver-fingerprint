#!/usr/bin/env python3
"""
Train a neural network to predict the driver from one lap of telemetry, then test it.

Examples:
  python train.py --model cnn                               # 1D ResNet, held-out weekends
  python train.py --model lstm
  python train.py --model cnn --split track                 # test on circuits never seen in training
  python train.py --model cnn --channels speed throttle brake   # without RPM and gear (driver vs car)
  python train.py --model cnn --track-norm                  # subtract each weekend's average lap first

Results go to runs/<name>/ : metrics.json, preds.parquet, model.pt, config.json, history.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import (DEFAULT_CHANNELS, RUNS, evaluate, load_dataset, make_split, normalise, save_run)
from models import build


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small random shift along the lap and a little amplitude jitter."""
    shift = int(torch.randint(-3, 4, (1,)))
    x = torch.roll(x, shifts=shift, dims=2)
    return x * (1 + 0.02 * torch.randn(x.shape[0], x.shape[1], 1, device=x.device))


@torch.no_grad()
def predict(model, X, device, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(device)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def transfer_breakdown(meta, split, preds):
    """For drivers who changed team: is a lap in the new car recognised as the driver himself,
    as the new teammate (same car), as an old teammate (old car), or someone else?"""
    from common import canon, transfers
    seen = meta[split.isin(["train", "val"])].assign(t=meta.team.map(canon))
    rows = []
    for d, (old, new) in transfers(meta).items():
        p = preds[preds.driver == d]
        if p.empty:
            continue
        new_mates = set(seen[(seen.t == new)].driver) - {d}
        old_mates = set(seen[seen.t.isin(old)].driver) - {d} - new_mates
        rows.append({"driver": d, "old_team": "/".join(old), "new_team": new, "laps": len(p),
                     "self": round((p.pred == d).mean(), 3),
                     "new_team_driver": round(p.pred.isin(new_mates).mean(), 3),
                     "old_team_driver": round(p.pred.isin(old_mates).mean(), 3)})
    df = pd.DataFrame(rows)
    df["other"] = (1 - df[["self", "new_team_driver", "old_team_driver"]].sum(1)).round(3)
    print("\nDrivers in their NEW team (never seen in training):")
    print(df.to_string(index=False))
    return df.to_dict("records")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="cnn", choices=["cnn", "lstm", "transformer"])
    ap.add_argument("--split", default="weekend", choices=["weekend", "track", "within", "transfer"])
    ap.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS)
    ap.add_argument("--track-norm", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-laps", type=int, default=200, help="drivers need this many training laps")
    ap.add_argument("--patience", type=int, default=8, help="stop after this many epochs without val gain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--L", type=int, default=300)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    device = pick_device(args.device)
    name = args.name or f"{args.model}_{args.split}_{'-'.join(args.channels)}{'_tracknorm' if args.track_norm else ''}_s{args.seed}"
    out = RUNS / name

    X, channels, meta = load_dataset(args.L)
    split = make_split(meta, args.split, seed=args.seed, min_laps=args.min_laps)
    classes = sorted(meta.loc[split == "train", "driver"].unique())
    if not classes:
        raise SystemExit("No drivers with enough training laps. Lower --min-laps or download more data.")
    cls = {d: i for i, d in enumerate(classes)}
    Z = normalise(X, channels, args.channels, meta, args.track_norm)
    sets = {k: np.where(split.values == k)[0] for k in ["train", "val", "test", "test_other", "test_transfer"]}
    y = meta.driver.map(cls).fillna(-1).astype(int).values
    print(f"device {device} | {len(classes)} drivers | " + " | ".join(f"{k} {len(v):,}" for k, v in sets.items()))

    model = build(args.model, len(args.channels), len(classes), args.L).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=max(1, int(np.ceil(len(sets["train"]) / args.batch_size))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr, ytr = torch.from_numpy(Z[sets["train"]]), torch.from_numpy(y[sets["train"]])

    best, best_state, history, bad = -1, None, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); perm = torch.randperm(len(Xtr)); total = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb, yb = augment(Xtr[b].to(device)), ytr[b].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(b)
        vset = sets["val"] if len(sets["val"]) else sets["test"]
        val_acc = float((predict(model, Z[vset], device).argmax(1) == y[vset]).mean())
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_acc": val_acc, "sec": time.time() - t0})
        print(f"epoch {epoch:2d}  loss {total / len(perm):.3f}  val acc {val_acc:.3f}  ({time.time() - t0:.0f}s)")
        if val_acc > best:
            best, bad = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break
    model.load_state_dict(best_state)

    metrics, frames = {"val_accuracy": round(best, 4), "params": n_params}, []
    for part in ["test", "test_other", "test_transfer"]:
        ix = sets[part]
        if not len(ix):
            continue
        p = predict(model, Z[ix], device)
        m = evaluate(y[ix], p.argmax(1), p, classes, meta.iloc[ix])
        metrics[part] = m
        f = meta.iloc[ix].copy(); f["part"] = part
        f["pred"] = np.array(classes)[p.argmax(1)]; f["confidence"] = p.max(1)
        frames.append(f)
        print(f"{part}: accuracy {m['accuracy']:.3f} (chance {m['chance']:.3f}), macro-F1 {m['macro_f1']:.3f}, "
              f"top-3 {m['top3_accuracy']:.3f}, team right {m['team_accuracy']:.3f}, "
              f"errors that are the teammate {m['errors_that_are_teammate']:.3f}")
    if len(sets["test_transfer"]):
        metrics["transfer_breakdown"] = transfer_breakdown(meta, split, frames[-1])
    config = {**vars(args), "classes": classes, "name": name}
    save_run(out, config, metrics, pd.concat(frames, ignore_index=True))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "config": config}, out / "model.pt")
    print(f"saved to {out.relative_to(RUNS.parent)}")


if __name__ == "__main__":
    main()
