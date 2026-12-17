#!/usr/bin/env python3
"""
Turn the raw OpenF1 downloads (data/raw) into a clean lap dataset for training.

For every session it:
  1. keeps only representative laps
       races / sprints: no lap 1, no pit-in or pit-out laps, no intermediate/wet tyres,
                        and no slow laps (> 107% of the session's median racing lap:
                        removes safety car, VSC, red flags, traffic jams and big mistakes)
       qualifying / practice: "push" laps only (within 103% of the driver's best, not pit-out)
  2. cuts that driver's telemetry between lap start and lap end
  3. fixes invalid readings (throttle/brake 104, gear > 8) by interpolating across them
  4. computes distance travelled from speed and resamples every lap onto the same
     grid of L points (default 300) from start line to finish line

Output (data/processed/):
  laps_L300.npz        X: float16 [n_laps, 6, L]  channels = speed, throttle, brake, gear, rpm, drs
  laps_meta.parquet    one row per lap: driver, team, year, event, circuit, session, lap number,
                       lap time, tyre compound and age, number of telemetry samples
  track_maps.parquet   x/y position resampled on the same distance grid, one per circuit and year
                       (used to draw saliency maps on the track)

Usage:  python preprocess.py            # all downloaded sessions
        python preprocess.py --L 300
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CHANNELS = ["speed", "throttle", "brake", "n_gear", "rpm", "drs"]
RACE_TYPES = {"R", "S"}
MIN_HZ = 3.0            # a lap needs at least ~3 samples per second of lap time
MAX_GAP_S = 2.0         # and no hole in the telemetry longer than this
DRS_OPEN = {10, 12, 14}  # DRS status codes that mean the flap is open


def select_laps(laps: pd.DataFrame, code: str, pit: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    laps = laps.dropna(subset=["lap_duration", "date_start"]).copy()
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    # tyre compound and age for each lap, from the stints table
    laps["compound"], laps["tyre_age"] = "UNKNOWN", np.nan
    for _, s in stints.iterrows():
        m = ((laps.driver_number == s.driver_number) & (laps.lap_number >= s.lap_start)
             & (laps.lap_number <= s.lap_end))
        laps.loc[m, "compound"] = s.get("compound") or "UNKNOWN"
        laps.loc[m, "tyre_age"] = (s.get("tyre_age_at_start") or 0) + laps.loc[m, "lap_number"] - s.lap_start
    laps = laps[~laps.compound.isin(["INTERMEDIATE", "WET"])]

    if code in RACE_TYPES:
        pit_laps = set(zip(pit.get("driver_number", []), pit.get("lap_number", [])))
        in_lap = [(d, n) in pit_laps for d, n in zip(laps.driver_number, laps.lap_number)]
        laps = laps[(laps.lap_number > 1) & ~laps.is_pit_out_lap & ~np.array(in_lap, dtype=bool)]
        if len(laps):
            laps = laps[laps.lap_duration <= 1.07 * laps.lap_duration.median()]
    else:
        laps = laps[~laps.is_pit_out_lap]
        best = laps.groupby("driver_number").lap_duration.transform("min")
        laps = laps[laps.lap_duration <= 1.03 * best]
    return laps


def clean_channels(tel: pd.DataFrame) -> np.ndarray:
    """Return [n, 6] float array with invalid readings interpolated over."""
    v = tel[CHANNELS].astype(float).copy()
    bad = (v.throttle > 100) | (v.brake > 100) | (v.n_gear > 8)
    v.loc[bad, ["throttle", "brake", "n_gear"]] = np.nan
    v["brake"] = (v.brake > 0).astype(float).where(v.brake.notna())
    v["drs"] = tel.drs.isin(DRS_OPEN).astype(float)
    v = v.interpolate(limit_direction="both").fillna(0.0)
    return v.values


def resample_lap(tel: pd.DataFrame, L: int):
    """Resample one lap of telemetry onto L points of equal distance. Returns (array [6, L], dist [n])."""
    t = (tel.date - tel.date.iloc[0]).dt.total_seconds().values
    speed = tel.speed.values.astype(float) / 3.6                      # m/s
    d = np.concatenate([[0.0], np.cumsum(np.diff(t) * 0.5 * (speed[1:] + speed[:-1]))])
    keep = np.concatenate([[True], np.diff(d) > 0])                   # interp needs increasing x
    d, vals = d[keep], clean_channels(tel)[keep]
    grid = np.linspace(0, d[-1], L)
    out = np.stack([np.interp(grid, d, vals[:, k]) for k in range(vals.shape[1])])
    out[3] = np.round(out[3])                                         # gear stays an integer
    return out, d[-1]


def process_session(folder: Path, L: int):
    meta = json.loads((folder / "meta.json").read_text())
    code = meta.get("session_code", folder.name)
    read = lambda n: pd.read_parquet(folder / f"{n}.parquet") if (folder / f"{n}.parquet").exists() else pd.DataFrame()
    laps, car, drivers = read("laps"), read("car_data"), read("drivers")
    pit, stints = read("pit"), read("stints")
    if laps.empty or car.empty:
        return [], [], None
    laps = select_laps(laps, code, pit, stints)
    info = drivers.drop_duplicates("driver_number").set_index("driver_number")
    car = car.sort_values("date")
    by_driver = {d: g.reset_index(drop=True) for d, g in car.groupby("driver_number")}

    X, rows = [], []
    for _, lap in laps.iterrows():
        g = by_driver.get(lap.driver_number)
        if g is None or lap.driver_number not in info.index:
            continue
        start = lap.date_start
        end = start + pd.Timedelta(seconds=float(lap.lap_duration))
        tel = g[(g.date >= start) & (g.date < end)]
        if len(tel) < MIN_HZ * lap.lap_duration:
            continue
        if tel.date.diff().dt.total_seconds().max() > MAX_GAP_S:
            continue
        arr, length = resample_lap(tel, L)
        d = info.loc[lap.driver_number]
        X.append(arr.astype(np.float16))
        rows.append({
            "driver": d.get("name_acronym"), "driver_name": d.get("full_name"),
            "driver_number": int(lap.driver_number), "team": d.get("team_name"),
            "year": int(meta["year"]), "event": meta["event"], "circuit": meta.get("circuit_short_name"),
            "circuit_key": meta.get("circuit_key"), "session": code,
            "weekend": f'{meta["year"]}-{meta["event"]}', "lap_number": int(lap.lap_number),
            "lap_time": float(lap.lap_duration), "compound": lap.compound,
            "tyre_age": float(lap.tyre_age) if pd.notna(lap.tyre_age) else np.nan,
            "n_samples": len(tel), "lap_length_m": round(float(length), 1),
        })

    # track map: one driver's x/y on the same distance grid, from their fastest clean lap
    track = None
    loc = read("location")
    if len(rows) and not loc.empty:
        m = pd.DataFrame(rows)
        for drv in loc.driver_number.unique():
            mine = m[m.driver_number == drv]
            if mine.empty:
                continue
            lap = laps[(laps.driver_number == drv) & (laps.lap_number == mine.loc[mine.lap_time.idxmin(), "lap_number"])].iloc[0]
            start, end = lap.date_start, lap.date_start + pd.Timedelta(seconds=float(lap.lap_duration))
            p = loc[(loc.driver_number == drv) & (loc.date >= start) & (loc.date < end)].sort_values("date")
            if len(p) < 50:
                continue
            frac = np.linspace(0, 1, len(p))          # position samples are roughly evenly spaced in time
            tel = by_driver[drv]; tel = tel[(tel.date >= start) & (tel.date < end)]
            # map time -> distance fraction using the car telemetry of the same lap
            tt = (tel.date - start).dt.total_seconds().values
            sp = tel.speed.values / 3.6
            dd = np.concatenate([[0], np.cumsum(np.diff(tt) * 0.5 * (sp[1:] + sp[:-1]))]); dd /= dd[-1]
            pt = (p.date - start).dt.total_seconds().values
            frac = np.interp(pt, tt, dd)
            grid = np.linspace(0, 1, L)
            track = pd.DataFrame({"year": int(meta["year"]), "circuit": meta.get("circuit_short_name"),
                                  "circuit_key": meta.get("circuit_key"), "i": np.arange(L),
                                  "x": np.interp(grid, frac, p.x.values), "y": np.interp(grid, frac, p.y.values)})
            break
    return X, rows, track


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=300, help="points per lap")
    ap.add_argument("--max-seconds", type=int, default=0, help="stop early (re-run continues from the cache)")
    args = ap.parse_args()
    folders = sorted(p.parent for p in RAW.rglob("_DONE"))
    print(f"{len(folders)} sessions found in {RAW}")
    X_all, meta_all, tracks = [], [], {}
    cache_dir = OUT / f"cache_L{args.L}"; cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for i, f in enumerate(folders, 1):
        key = "__".join(f.relative_to(RAW).parts)
        c = cache_dir / f"{key}.npz"
        if c.exists() and c.stat().st_mtime >= (f / "_DONE").stat().st_mtime:
            d = np.load(c, allow_pickle=True)
            X, rows = list(d["X"]), pd.read_json(io.StringIO(str(d["meta"]))).to_dict("records")
            track = pd.read_json(io.StringIO(str(d["track"]))) if str(d["track"]) else None
        else:
            if args.max_seconds and time.time() - t_start > args.max_seconds:
                print(f"  stopping after {args.max_seconds}s; run again to continue"); return
            try:
                X, rows, track = process_session(f, args.L)
            except Exception as exc:
                print(f"  [{i}/{len(folders)}] {f.relative_to(RAW)}: FAILED {type(exc).__name__}: {exc}")
                continue
            np.savez_compressed(c, X=np.array(X, dtype=np.float16).reshape(-1, len(CHANNELS), args.L),
                                meta=pd.DataFrame(rows).to_json(), track=track.to_json() if track is not None else "")
            print(f"  [{i}/{len(folders)}] {f.relative_to(RAW)}: {len(rows)} laps")
        X_all += X; meta_all += rows
        if track is not None and len(track):
            k = (int(track.year.iloc[0]), str(track.circuit.iloc[0]))
            if k not in tracks or f.name in RACE_TYPES:
                tracks[k] = track
    if not X_all:
        raise SystemExit("No laps extracted.")
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.stack(X_all)
    meta = pd.DataFrame(meta_all)
    np.savez_compressed(OUT / f"laps_L{args.L}.npz", X=X, channels=np.array(CHANNELS))
    meta.to_parquet(OUT / "laps_meta.parquet", index=False)
    if tracks:
        pd.concat(tracks.values(), ignore_index=True).to_parquet(OUT / "track_maps.parquet", index=False)
    print(f"\nSaved {len(meta):,} laps, tensor {X.shape} ({X.nbytes / 1e6:.0f} MB in memory)")
    print(meta.groupby(["year", "session"]).size().unstack(fill_value=0).to_string())
    print(f"\nDrivers: {meta.driver.nunique()}, weekends: {meta.weekend.nunique()}, circuits: {meta.circuit.nunique()}")


if __name__ == "__main__":
    main()
