#!/usr/bin/env python3
"""
Download F1 lap timing + car telemetry from the free OpenF1 API (api.openf1.org)
and save it as Parquet. Historical data (2023 onwards) needs no login or key.

Output layout:  data/raw/<year>/<meeting-date>_<meeting>/<Q|R|...>/
    laps.parquet            one row per driver-lap: lap/sector times, speed traps, pit-out flag
    car_data.parquet        ~3.7 Hz telemetry per driver: speed, rpm, n_gear, throttle, brake, drs
    location.parquet        ~4 Hz x, y, z position (one driver by default: enough for the track map)
    stints.parquet          tyre compound + tyre age per stint
    pit.parquet             pit stops
    race_control.parquet    flags, safety cars, deleted laps ...
    weather.parquet         air/track temperature, rain, wind (once a minute)
    drivers.parquet         driver number -> name, acronym, team
    session_result.parquet  final classification
    meta.json               session info
    _DONE                   marker: session fully saved, re-runs skip it

Nothing is cleaned or resampled here, so the download only ever has to run once.
Re-running is safe: finished sessions are skipped and failed ones are retried.
Every attempt is logged to data/download_log.csv.

Usage:
    python download_f1.py --test                 # one session (~2 min) to check everything works
    python download_f1.py                        # 2023-2026, races + sprints (~2 h)
    python download_f1.py --sessions Q           # add qualifying later (~1.5 h)
    python download_f1.py --years 2024 2025 --sessions Q R S
    python download_f1.py --years 2024 --event bahrain --sessions FP1 FP2 FP3 Q R   # one weekend
"""
import argparse
import csv
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

API = "https://api.openf1.org/v1"
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "raw"
LOG_FILE = ROOT / "data" / "download_log.csv"
LOG_FIELDS = ["time", "year", "event", "session", "session_key", "status",
              "drivers", "laps", "car_rows", "location_rows", "seconds", "error"]

# OpenF1 session names for each short code
SESSION_NAMES = {
    "Q": ["Qualifying"],
    "R": ["Race"],
    "S": ["Sprint"],
    "SQ": ["Sprint Qualifying", "Sprint Shootout"],
    "FP1": ["Practice 1"], "FP2": ["Practice 2"], "FP3": ["Practice 3"],
}
MIN_INTERVAL_S = 2.2      # ~27 requests/min, just under the free tier's 30/min
SMALL_ENDPOINTS = ["stints", "pit", "race_control", "weather", "session_result"]


class TooMuchData(Exception):
    """OpenF1 refused a query because the response would be too large (HTTP 422)."""


class OpenF1:
    def __init__(self):
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "f1-driver-fingerprint (student deep learning project)"
        self._last = 0.0
        self.calls = 0

    def _throttle(self):
        wait = self._last + MIN_INTERVAL_S - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        self.calls += 1

    def get(self, endpoint: str, **params) -> list:
        """GET /endpoint?params with rate limiting and retries. Returns a list of records."""
        last_err = ""
        for attempt in range(1, 8):
            self._throttle()
            try:
                r = self.http.get(f"{API}/{endpoint}", params=params, timeout=180)
            except requests.RequestException as exc:
                last_err = f"network error: {exc}"
                time.sleep(min(15 * attempt, 120))
                continue
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if r.status_code == 404:          # OpenF1 answers 404 when nothing matches
                return []
            if r.status_code == 422:
                raise TooMuchData(r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:
                try:
                    pause = int(r.headers.get("Retry-After", ""))
                except ValueError:
                    pause = 60 if r.status_code == 429 else 20 * attempt
                last_err = f"HTTP {r.status_code}"
                print(f"      ({endpoint}: HTTP {r.status_code}, waiting {pause}s)")
                time.sleep(pause)
                continue
            raise RuntimeError(f"{endpoint}: HTTP {r.status_code}: {r.text[:200]}")
        raise RuntimeError(f"{endpoint}: gave up after retries ({last_err})")

    def get_raw_query(self, endpoint: str, query: str) -> list:
        """Same as get(), but sends the query string exactly as written (for date>=... filters)."""
        last_err = ""
        for attempt in range(1, 8):
            self._throttle()
            req = urllib.request.Request(f"{API}/{endpoint}?{query}",
                                         headers={"User-Agent": self.http.headers["User-Agent"]})
            try:
                with urllib.request.urlopen(req, timeout=180, context=SSL_CTX) as resp:
                    data = json.loads(resp.read().decode())
                    return data if isinstance(data, list) else []
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return []
                if exc.code == 422:
                    raise TooMuchData(str(exc))
                last_err = f"HTTP {exc.code}"
                time.sleep(60 if exc.code == 429 else 20 * attempt)
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = f"network error: {exc}"
                time.sleep(min(15 * attempt, 120))
        raise RuntimeError(f"{endpoint}: gave up after retries ({last_err})")


def slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def frame(records) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in ("date", "date_start", "date_end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601", errors="coerce")
    return df


def to_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False, compression="zstd")
    except Exception:
        df = df.copy()
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype("string")
        df.to_parquet(path, index=False, compression="zstd")


def fetch_telemetry(api: OpenF1, endpoint: str, session: dict, driver: int) -> pd.DataFrame:
    """car_data / location for one driver. Falls back to 20-minute chunks if OpenF1 says 'too much'."""
    sk = session["session_key"]
    try:
        return frame(api.get(endpoint, session_key=sk, driver_number=driver))
    except TooMuchData:
        pass
    start = pd.Timestamp(session["date_start"]).tz_convert("UTC") - pd.Timedelta(hours=1)
    end = pd.Timestamp(session["date_end"]).tz_convert("UTC") + pd.Timedelta(hours=1)
    parts, t = [], start
    while t < end:
        t2 = min(t + pd.Timedelta(minutes=20), end)
        fmt = "%Y-%m-%dT%H:%M:%S"
        query = (f"session_key={sk}&driver_number={driver}"
                 f"&date>={t.strftime(fmt)}&date<{t2.strftime(fmt)}")
        parts.append(frame(api.get_raw_query(endpoint, query)))
        t = t2
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates(subset=["date"]).sort_values("date", ignore_index=True)


def export_session(api: OpenF1, session: dict, dest: Path, meta: dict, location: str = "one") -> dict:
    sk = session["session_key"]
    drivers = frame(api.get("drivers", session_key=sk))
    laps = frame(api.get("laps", session_key=sk))
    if laps.empty:
        raise RuntimeError("no laps returned")

    numbers = sorted({int(n) for n in pd.concat([drivers.get("driver_number", pd.Series(dtype=int)),
                                                  laps["driver_number"]]).dropna()})
    car_parts, loc_parts = [], []
    print(f"      telemetry for {len(numbers)} drivers: ", end="", flush=True)
    lap_counts = laps.groupby("driver_number").size()
    loc_drivers = (numbers if location == "all"
                   else [int(lap_counts.idxmax())] if location == "one" else [])
    for n in numbers:
        car_parts.append(fetch_telemetry(api, "car_data", session, n))
        if n in loc_drivers:   # x/y position: one driver is enough to draw the track map
            loc_parts.append(fetch_telemetry(api, "location", session, n))
        print(n, end=" ", flush=True)
    print()
    car = pd.concat([p for p in car_parts if not p.empty] or [pd.DataFrame()], ignore_index=True)
    loc = pd.concat([p for p in loc_parts if not p.empty] or [pd.DataFrame()], ignore_index=True)
    if car.empty:
        raise RuntimeError("no car telemetry returned")

    small = {}
    for name in SMALL_ENDPOINTS:
        try:
            small[name] = frame(api.get(name, session_key=sk))
        except Exception as exc:
            print(f"      (could not get {name}: {exc})")
            small[name] = pd.DataFrame()

    dest.mkdir(parents=True, exist_ok=True)
    to_parquet(laps, dest / "laps.parquet")
    to_parquet(car, dest / "car_data.parquet")
    to_parquet(loc, dest / "location.parquet")
    to_parquet(drivers, dest / "drivers.parquet")
    for name, df in small.items():
        if not df.empty:
            to_parquet(df, dest / f"{name}.parquet")

    meta = {**meta, "missing": [n for n, d in small.items() if d.empty] + (["location"] if loc.empty else []),
            "location_drivers": loc_drivers,
            "downloaded_at": datetime.now().isoformat(timespec="seconds"), "source": API}
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (dest / "_DONE").write_text(meta["downloaded_at"])
    return {"drivers": len(numbers), "laps": len(laps), "car_rows": len(car), "location_rows": len(loc)}


def build_targets(api: OpenF1, years, codes) -> list:
    name_to_code = {name: code for code in codes for name in SESSION_NAMES[code]}
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)
    targets = []
    for year in years:
        sessions = api.get("sessions", year=year)
        meetings = {m["meeting_key"]: m for m in api.get("meetings", year=year)}
        for s in sessions:
            code = name_to_code.get(s.get("session_name"))
            if code is None or s.get("is_cancelled"):
                continue
            end = pd.to_datetime(s.get("date_end"), utc=True, errors="coerce")
            if pd.isna(end) or end > cutoff:
                continue
            m = meetings.get(s.get("meeting_key"), {})
            name = m.get("meeting_name") or f"{s.get('country_name', '')} {s.get('location', '')}"
            mdate = str(m.get("date_start") or s.get("date_start"))[:10]
            targets.append({"year": year, "code": code, "session": s, "event": name,
                            "folder": OUT_DIR / str(year) / f"{mdate}_{slug(name)}" / code})
    targets.sort(key=lambda t: str(t["session"].get("date_start")))
    return targets


def log_row(**row) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    ap.add_argument("--sessions", nargs="+", default=["R", "S"], choices=list(SESSION_NAMES))
    ap.add_argument("--location", default="one", choices=["one", "all", "none"],
                    help="x/y position for one driver (enough for track maps, default), all drivers, or none")
    ap.add_argument("--event", default=None,
                    help="only events whose name contains this text, e.g. --event bahrain")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--test", action="store_true", help="download a single session (2024 Bahrain qualifying)")
    args = ap.parse_args()

    api = OpenF1()
    years, codes = ([2024], ["Q"]) if args.test else (args.years, args.sessions)
    print(f"Fetching session lists for {years} from OpenF1 ...")
    targets = build_targets(api, years, codes)
    if args.event:
        targets = [t for t in targets if args.event.lower() in t["event"].lower()]
    if args.test:
        targets = targets[:1]
    todo = [t for t in targets if not (t["folder"] / "_DONE").exists()]
    print(f"{len(targets)} sessions found, {len(targets) - len(todo)} already downloaded, "
          f"{len(todo)} to go (roughly {len(todo) * (2.6 if args.location == 'all' else 1.1) / 60:.1f} h at the free rate limit).\n")

    done = failed = 0
    started = time.time()
    for i, t in enumerate(todo, 1):
        s = t["session"]
        tag = f"[{i}/{len(todo)}] {t['year']} {t['event']} {t['code']}"
        print(tag)
        meta = {"year": t["year"], "event": t["event"], "session_code": t["code"],
                **{k: s.get(k) for k in ("session_key", "meeting_key", "session_name", "session_type",
                                         "date_start", "date_end", "circuit_key", "circuit_short_name",
                                         "country_name", "location", "gmt_offset")}}
        for attempt in range(1, args.max_retries + 1):
            t0 = time.time()
            try:
                stats = export_session(api, s, t["folder"], meta, args.location)
                secs = round(time.time() - t0)
                print(f"   OK  {stats['drivers']} drivers, {stats['laps']} laps, "
                      f"{stats['car_rows']:,} telemetry rows ({secs}s)")
                log_row(time=datetime.now().isoformat(timespec="seconds"), year=t["year"], event=t["event"],
                        session=t["code"], session_key=s["session_key"], status="ok", seconds=secs, **stats)
                done += 1
                break
            except KeyboardInterrupt:
                print("\nStopped. Run the same command again to resume.")
                sys.exit(1)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"   attempt {attempt} failed -> {msg[:200]}")
                log_row(time=datetime.now().isoformat(timespec="seconds"), year=t["year"], event=t["event"],
                        session=t["code"], session_key=s["session_key"], status=f"fail_{attempt}",
                        seconds=round(time.time() - t0), error=msg[:500])
                if attempt < args.max_retries:
                    time.sleep(60 * attempt)
        else:
            failed += 1

    mins = (time.time() - started) / 60
    print(f"\nFinished in {mins:.0f} min: {done} downloaded, {failed} failed, {api.calls} API calls.")
    if failed:
        print("Re-run the same command later to retry the failed sessions (see data/download_log.csv).")
    if args.test and done:
        dest = targets[0]["folder"]
        laps = pd.read_parquet(dest / "laps.parquet")
        car = pd.read_parquet(dest / "car_data.parquet")
        print(f"\nTest looks good ({dest.relative_to(ROOT)}). Sample:")
        print(laps[["driver_number", "lap_number", "lap_duration", "is_pit_out_lap"]].head())
        print(car[["driver_number", "date", "speed", "throttle", "brake", "n_gear"]].head())
        print("\nNow run the full download:  caffeinate -i python download_f1.py")


if __name__ == "__main__":
    main()
