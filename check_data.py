#!/usr/bin/env python3
"""Check every downloaded session in data/raw: files present, drivers, laps, telemetry rate and coverage.

Usage:  python check_data.py                 # all sessions
        python check_data.py bahrain         # only folders whose path contains 'bahrain'
"""
import sys
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw"
FILES = ["laps", "car_data", "location", "drivers", "stints", "pit", "race_control", "weather", "session_result"]


def check(folder: Path) -> dict:
    row = {"session": str(folder.relative_to(RAW))}
    row["missing_files"] = ",".join(f for f in FILES if not (folder / f"{f}.parquet").exists()) or "-"
    laps = pd.read_parquet(folder / "laps.parquet")
    car = pd.read_parquet(folder / "car_data.parquet")
    loc = pd.read_parquet(folder / "location.parquet") if (folder / "location.parquet").exists() else pd.DataFrame()
    row["drivers_laps"] = laps.driver_number.nunique()
    row["drivers_car"] = car.driver_number.nunique()
    row["drivers_loc"] = loc.driver_number.nunique() if len(loc) else 0
    timed = laps.dropna(subset=["lap_duration", "date_start"])
    row["laps_timed"] = len(timed)
    dt = car.sort_values(["driver_number", "date"]).groupby("driver_number")["date"].diff().dt.total_seconds()
    row["car_hz"] = round(1 / dt.median(), 2)
    row["gaps_over_2s"] = int((dt > 2).sum())
    # how many timed laps actually have telemetry inside them
    car = car.sort_values("date")
    n_ok, samples = 0, []
    for drv, g in timed.groupby("driver_number"):
        c = car.loc[car.driver_number == drv, "date"].values
        for _, l in g.iterrows():
            a = pd.Timestamp(l.date_start).to_datetime64()
            b = a + pd.Timedelta(seconds=float(l.lap_duration)).to_timedelta64()
            n = ((c >= a) & (c < b)).sum()
            samples.append(n / l.lap_duration)
            n_ok += n / l.lap_duration > 3   # at least ~3 samples per second of lap
    row["laps_with_telemetry"] = f"{n_ok}/{len(timed)}"
    row["median_laps_per_driver"] = int(timed.groupby("driver_number").size().median()) if len(timed) else 0
    return row


def main():
    filt = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    folders = sorted(p.parent for p in RAW.rglob("_DONE") if filt in str(p.parent).lower())
    if not folders:
        sys.exit(f"No downloaded sessions found in {RAW}" + (f" matching '{filt}'" if filt else ""))
    rows = []
    for f in folders:
        try:
            rows.append(check(f))
        except Exception as exc:
            rows.append({"session": str(f.relative_to(RAW)), "missing_files": f"ERROR {exc}"})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 500)
    print(df.to_string(index=False))
    bad = df[(df.get("missing_files", "-") != "-") | (df.get("drivers_car", 0) < df.get("drivers_laps", 0))]
    print(f"\n{len(df)} sessions checked, {len(bad)} with missing files or drivers lacking telemetry.")


if __name__ == "__main__":
    main()
