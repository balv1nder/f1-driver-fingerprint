#!/usr/bin/env python3
"""
Interactive demo for the video presentation: pick a held-out lap and see who the model thinks drove it.

  streamlit run app.py

Needs data/processed/ (from preprocess.py) and the trained runs in runs/. Only laps the models never
saw in training are offered (held-out weekends, or the new-team laps of the transfer split).
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

from common import PROCESSED, RUNS, canon, load_dataset, make_split, normalise
from models import build

FULL = "cnn_weekend_speed-throttle-brake-n_gear-rpm_s0"
NO_CAR = "cnn_weekend_speed-throttle-brake_s0"
TRANSFER = "cnn_transfer_speed-throttle-brake-n_gear-rpm_s0"
TRANSFER_NO_CAR = "cnn_transfer_speed-throttle-brake_s0"

# colours by role (validated categorical slots + one sequential ramp, see the dataviz palette)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
INK, MUTED = "#0b0b0b", "#52514e"
SEQ = [[0, "#cde2fb"], [0.25, "#86b6ef"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1, "#0d366b"]]
UNITS = {"speed": "Speed (km/h)", "throttle": "Throttle (%)", "brake": "Brake", "n_gear": "Gear", "rpm": "RPM"}
SHOW = ["speed", "throttle", "brake", "n_gear", "rpm"]

st.set_page_config(page_title="Whose lap is it?", layout="wide")
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- data and models (cached)

@st.cache_resource(show_spinner="Loading 93k laps...")
def data():
    X, channels, meta = load_dataset(300)
    tracks = pd.read_parquet(PROCESSED / "track_maps.parquet")
    team_of = meta.groupby(["year", "driver"]).team.agg(lambda s: s.mode().iloc[0]).to_dict()
    names = meta.drop_duplicates("driver").set_index("driver").driver_name.str.title().to_dict()
    return X, channels, meta, tracks, team_of, names


@st.cache_resource(show_spinner="Loading model...")
def run(name):
    ckpt = torch.load(RUNS / name / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build(cfg["model"], len(cfg["channels"]), len(cfg["classes"]), cfg["L"])
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _, _, meta, *_ = data()
    split = make_split(meta, cfg["split"], seed=cfg["seed"], min_laps=cfg["min_laps"])
    metrics = json.loads((RUNS / name / "metrics.json").read_text())
    return model, cfg, split.values, metrics


def predict(name, ix):
    """Softmax over drivers for the laps at rows ix of the dataset."""
    X, channels, *_ = data()
    model, cfg, *_ = run(name)
    z = normalise(X[np.atleast_1d(ix)], channels, cfg["channels"])
    return torch.softmax(model(torch.from_numpy(z)), 1).numpy()


def saliency(name, i, k):
    """|gradient x input| of class k for one lap, summed over channels -> one value per lap position."""
    X, channels, *_ = data()
    model, cfg, *_ = run(name)
    x = torch.from_numpy(normalise(X[[i]], channels, cfg["channels"])).requires_grad_(True)
    with torch.enable_grad():
        model(x)[0, k].backward()
    s = (x.grad * x).abs()[0].sum(0).numpy()
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def teammates(year, team, driver):
    _, _, meta, *_ = data()
    return set(meta[(meta.year == year) & (meta.team == team)].driver) - {driver}


@st.cache_data
def results_table():
    def acc(name, part="test", key="accuracy"):
        return json.loads((RUNS / name / "metrics.json").read_text())[part][key] * 100
    seeds = [acc(f"cnn_weekend_speed-throttle-brake-n_gear-rpm_s{s}") for s in range(3)]
    models = pd.DataFrame([
        ("Random forest", acc("rf_weekend_speed-throttle-brake-n_gear-rpm_s0"), 0),
        ("Transformer", acc("transformer_weekend_speed-throttle-brake-n_gear-rpm_s0"), 0),
        ("LSTM", acc("lstm_weekend_speed-throttle-brake-n_gear-rpm_s0"), 0),
        ("1D ResNet (CNN)", np.mean(seeds), np.std(seeds, ddof=1)),
    ], columns=["model", "accuracy", "std"])
    unseen = pd.DataFrame([("Random forest", acc("rf_track_speed-throttle-brake-n_gear-rpm_s0")),
                           ("1D ResNet (CNN)", acc("cnn_track_speed-throttle-brake-n_gear-rpm_s0"))],
                          columns=["model", "accuracy"])
    ablation = pd.DataFrame([
        ("Speed, throttle, brake, gear, RPM", acc(FULL)),
        ("RPM only", acc("cnn_weekend_rpm_s0")),
        ("Speed, throttle, brake", acc(NO_CAR)),
        ("Throttle, brake", acc("cnn_weekend_throttle-brake_s0")),
    ], columns=["channels", "accuracy"])
    return models, unseen, ablation


@st.cache_data
def full_preds():
    return pd.read_parquet(RUNS / FULL / "preds.parquet").query("part == 'test'")


# ---------------------------------------------------------------- charts

def _style(fig, height):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=36, b=10),
                      font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white"))
    return fig


def telemetry_fig(laps):
    """laps: list of (label, row index, colour). One panel per channel, x = distance along the lap."""
    X, channels, meta, *_ = data()
    fig = make_subplots(rows=len(SHOW), cols=1, shared_xaxes=True, vertical_spacing=0.025)
    for label, i, colour in laps:
        km = np.linspace(0, meta.lap_length_m.iat[i] / 1000, X.shape[2])
        for r, c in enumerate(SHOW, 1):
            y = X[i, channels.index(c)].astype(float)
            fig.add_trace(go.Scatter(x=km, y=y, name=label, legendgroup=label, showlegend=r == 1,
                                     line=dict(color=colour, width=2, shape="hv" if c in ("brake", "n_gear") else "linear"),
                                     hovertemplate=f"{label}<br>%{{x:.2f}} km<br>{UNITS[c]}: %{{y:.0f}}<extra></extra>"),
                          row=r, col=1)
            fig.update_yaxes(title_text=UNITS[c], title_font_size=11, row=r, col=1, gridcolor="#eeeeec")
    fig.update_xaxes(title_text="distance along the lap (km)", row=len(SHOW), col=1)
    fig = _style(fig, 580)
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0,
                                                         bgcolor="rgba(0,0,0,0)"), margin_t=40)
    return fig


def track_fig(year, circuit, s, title):
    _, _, _, tracks, *_ = data()
    tm = tracks[(tracks.year == year) & (tracks.circuit == circuit)].sort_values("i")
    fig = go.Figure()
    if tm.empty:
        return None
    fig.add_trace(go.Scatter(x=tm.x, y=tm.y, mode="lines", line=dict(color="#e4e3df", width=14),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=tm.x, y=tm.y, mode="markers", showlegend=False,
                             marker=dict(size=9, color=s, colorscale=SEQ, cmin=0, cmax=1,
                                         colorbar=dict(title="importance", thickness=10, len=0.6)),
                             customdata=np.c_[np.arange(len(tm)) / len(tm) * 100, s],
                             hovertemplate="%{customdata[0]:.0f}% into the lap<br>importance %{customdata[1]:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=tm.x.iloc[:1], y=tm.y.iloc[:1], mode="markers+text", text=["start"],
                             textposition="top center", marker=dict(size=12, color=INK, symbol="diamond"),
                             hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(title=dict(text=title, font_size=14))
    return _style(fig, 430)


def guess_fig(proba, classes, truth, mates, title, reveal=True, k=5, mate_tag="teammate"):
    """Top-k guesses as horizontal bars: true driver blue, a driver of the same car orange, others grey."""
    _, _, _, _, _, names = data()
    top = np.argsort(-proba)[:k][::-1]
    drv = [classes[j] for j in top]
    colours = [BLUE if reveal and d == truth else ORANGE if reveal and d in mates else GREY for d in drv]
    tags = [" (true driver)" if reveal and d == truth else f" ({mate_tag})" if reveal and d in mates else "" for d in drv]
    fig = go.Figure(go.Bar(x=proba[top] * 100, y=[f"{d}{t}" for d, t in zip(drv, tags)], orientation="h",
                           marker=dict(color=colours, cornerradius=4), text=[f"{p:.0f}%" for p in proba[top] * 100],
                           textposition="outside", textfont_color=INK,
                           customdata=[names.get(d, d) for d in drv],
                           hovertemplate="%{customdata}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 115], title_text="model confidence (%)", gridcolor="#eeeeec")
    fig.update_layout(title=dict(text=title, font_size=14), bargap=0.35)
    return _style(fig, 260)


def bar_fig(labels, values, title, err=None, chance=None, colour=BLUE, height=280):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=colour, cornerradius=4),
                           text=[f"{v:.1f} ± {e:.1f}%" if e else f"{v:.1f}%"
                                 for v, e in zip(values, err if err is not None else [0] * len(values))], textposition="inside", insidetextanchor="end",
                           textfont_color="white", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    if chance:
        fig.add_vline(x=chance, line=dict(color=MUTED, dash="dot", width=1.5))
    fig.update_xaxes(range=[0, 105], gridcolor="#eeeeec", title_text="accuracy on held-out laps (%)"
                     + (f" · dotted line = chance ({chance:.1f}%)" if chance else ""))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=dict(text=title, font_size=14), bargap=0.35)
    return _style(fig, height)


def transfer_fig(breakdown, title):
    df = pd.DataFrame(breakdown)
    df["label"] = df.driver + "  " + df.old_team.str.replace("/", " / ") + " → " + df.new_team
    parts = [("self", "himself", BLUE), ("new_team_driver", "a driver of the new team's car", ORANGE),
             ("old_team_driver", "a driver of his old team's car", AQUA), ("other", "someone else", GREY)]
    fig = go.Figure()
    for col, label, colour in parts:
        fig.add_trace(go.Bar(y=df.label, x=df[col] * 100, name=label, orientation="h",
                             marker=dict(color=colour, line=dict(color="white", width=2)),
                             hovertemplate="%{y}<br>" + label + ": %{x:.0f}%<extra></extra>"))
    fig.update_layout(barmode="stack", title=dict(text=title, font_size=14),
                      legend=dict(orientation="h", y=-0.18, x=0, traceorder="normal"), bargap=0.3)
    fig.update_xaxes(range=[0, 100], title_text="share of the driver's laps in the NEW car (%)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, 440)


def confusion_fig(p):
    _, _, _, _, team_of, names = data()
    team = p.groupby("driver").team.agg(lambda s: canon(s.mode().iloc[0]))
    order = team.sort_values().index.tolist()
    cm = pd.crosstab(p.driver, p.pred, normalize="index").reindex(index=order, columns=order, fill_value=0)
    fig = go.Figure(go.Heatmap(z=cm.values * 100, x=order, y=order, colorscale=[[0, "#ffffff"]] + SEQ[1:],
                               zmin=0, zmax=100, xgap=1, ygap=1,
                               colorbar=dict(title="% of laps", thickness=10),
                               hovertemplate="true %{y}, predicted %{x}: %{z:.1f}%<extra></extra>"))
    i = 0                                   # outline teammate blocks
    while i < len(order):
        j = i
        while j + 1 < len(order) and team[order[j + 1]] == team[order[i]]:
            j += 1
        fig.add_shape(type="rect", x0=i - .5, x1=j + .5, y0=i - .5, y1=j + .5, line=dict(color=ORANGE, width=2))
        i = j + 1
    fig.update_yaxes(autorange="reversed", title_text="true driver")
    fig.update_xaxes(title_text="predicted driver", tickangle=-90)
    fig.update_layout(title=dict(text="Confusion matrix, held-out weekends (orange boxes = teammates)", font_size=14))
    return _style(fig, 640)


def verdict(pred, truth, mates, why="the teammate driving the same car"):
    if pred == truth:
        st.success(f"Correct: the model says **{pred}**.")
    elif pred in mates:
        st.warning(f"Wrong, but it named **{pred}**, {why}.")
    else:
        st.error(f"Wrong: the model says **{pred}**.")


# ---------------------------------------------------------------- page

X, channels, meta, tracks, team_of, names = data()
_, full_cfg, full_split, full_metrics = run(FULL)
classes = full_cfg["classes"]
test_ix = np.where((full_split == "test") & meta.driver.isin(classes).values)[0]
_, _, tr_split, tr_metrics = run(TRANSFER)

st.title("Whose lap is it?")
st.caption("Identifying Formula 1 drivers from one lap of car telemetry, and why the car gets in the way. "
           "Balvinder Singh & Supraja, Deep Learning course project, CentraleSupélec 2026.")
models_df, unseen_df, ablation_df = results_table()
cnn = models_df.iloc[-1]
c = st.columns(5)
c[0].metric("clean laps (2023–2026)", f"{len(meta):,}")
c[1].metric("drivers to choose from", f"{len(classes)}", help="chance = 3.4%")
c[2].metric("one lap, unseen weekends", f"{cnn.accuracy:.1f}%", help=f"CNN, mean ± {cnn['std']:.1f} over 3 seeds")
c[3].metric("whole race, majority vote", "98.1%")
c[4].metric("drivers in a NEW car", f"{tr_metrics['test_transfer']['accuracy'] * 100:.1f}%",
            help="team-transfer test: laps in the new team were never seen in training")

tab_lap, tab_transfer, tab_results, tab_data = st.tabs(
    ["Guess the driver", "Driver or car?", "Results", "How a lap becomes a tensor"])

# ---- tab 1: one held-out lap -> prediction
with tab_lap:
    tm = meta.iloc[test_ix]
    mode = st.radio("mode", ["Choose a lap", "Mystery lap"], horizontal=True, label_visibility="collapsed")
    if mode == "Choose a lap":
        a, b, cc = st.columns([2, 2, 1])
        races = tm.drop_duplicates(["weekend", "session"]).sort_values(["year", "event"])
        race_label = {(r.weekend, r.session): f"{r.year} {r.event}{' (sprint)' if r.session == 'S' else ''}"
                      for r in races.itertuples()}
        race = a.selectbox("race (held out from training)", list(race_label), format_func=race_label.get,
                           index=next((k for k, (w, s) in enumerate(race_label) if "Monaco" in w and "2025" in w), 0))
        in_race = tm[(tm.weekend == race[0]) & (tm.session == race[1])]
        drivers = in_race.groupby("driver").team.first().sort_values()
        drv = b.selectbox("driver", drivers.index, format_func=lambda d: f"{d} · {names[d]} ({drivers[d]})",
                          index=list(drivers.index).index("LEC") if "LEC" in drivers.index else 0)
        laps = in_race[in_race.driver == drv].sort_values("lap_number")
        lap_no = cc.selectbox("lap", laps.lap_number.astype(int))
        i = int(laps.index[laps.lap_number == lap_no][0])
        reveal = True
    else:
        a, b = st.columns([1, 3])
        if a.button("New mystery lap", type="primary") or "mystery" not in st.session_state:
            st.session_state.mystery = int(np.random.default_rng().choice(test_ix))
            st.session_state.revealed = False
        if b.button("Reveal the driver"):
            st.session_state.revealed = True
        i, reveal = st.session_state.mystery, st.session_state.revealed
    lap = meta.iloc[i]
    mates = teammates(lap.year, lap.team, lap.driver)
    who = f"{lap.driver} · {names[lap.driver]} ({lap.team})" if reveal else "??? (hidden)"
    st.markdown(f"**{lap.year} {lap.event}**, lap {int(lap.lap_number)} · driver: **{who}** · "
                f"tyre {lap.compound}, {int(lap.tyre_age)} laps old · lap time {lap.lap_time:.3f} s")

    p_full, p_nocar = predict(FULL, i)[0], predict(NO_CAR, i)[0]
    left, right = st.columns([3, 2])
    with left:
        others = tm[(tm.weekend == lap.weekend) & (tm.session == lap.session)]
        cmp_opts = ["(none)"] + sorted(set(others.driver) - {lap.driver}) if reveal else ["(none)"]
        mate = next(iter(sorted(mates & set(cmp_opts))), None)
        cmp = st.selectbox("overlay another driver's lap from the same race (same lap number if possible)",
                           cmp_opts, index=cmp_opts.index(mate) if mate else 0)
        traces = [(lap.driver if reveal else "mystery lap", i, BLUE)]
        if cmp != "(none)":
            o = others[others.driver == cmp]
            j = o.index[np.argmin(np.abs(o.lap_number.values - lap.lap_number))]
            traces.append((f"{cmp} lap {int(meta.lap_number.iat[j])}", int(j), ORANGE))
        st.plotly_chart(telemetry_fig(traces), width="stretch")
    with right:
        k = int(np.argmax(p_full))
        fig = track_fig(lap.year, lap.circuit, saliency(FULL, i, k),
                        f"Where the model looked to answer {classes[k]}")
        if fig:
            st.plotly_chart(fig, width="stretch")
        st.caption("Saliency |∇x · x| of the predicted driver, summed over channels. Darker = this part of the lap "
                   "changed the answer most.")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(guess_fig(p_full, classes, lap.driver, mates, "CNN, all 5 channels", reveal), width="stretch")
        if reveal:
            verdict(classes[int(np.argmax(p_full))], lap.driver, mates)
    with g2:
        st.plotly_chart(guess_fig(p_nocar, classes, lap.driver, mates, "CNN without RPM and gear", reveal),
                        width="stretch")
        if reveal:
            verdict(classes[int(np.argmax(p_nocar))], lap.driver, mates)

    if reveal:
        same = tm[(tm.weekend == lap.weekend) & (tm.session == lap.session) & (tm.driver == lap.driver)]
        votes = pd.Series(np.array(classes)[predict(FULL, same.index.values).argmax(1)]).value_counts()
        st.markdown(f"**Whole race:** over all {len(same)} clean laps of {lap.driver} in this race, the single-lap "
                    f"guesses were " + ", ".join(f"**{d}** {n}" for d, n in votes.head(4).items())
                    + f" → majority vote: **{votes.index[0]}** {'✓' if votes.index[0] == lap.driver else '✗'}")

# ---- tab 2: team transfer
with tab_transfer:
    st.markdown("Each driver races their own car, so a model can score well by recognising **the car**. "
                "To separate the two we hold out every lap that nine drivers did **after changing team**: the "
                "model only knows them from their old car. Who does it think is driving the new car?")
    channels_choice = st.radio("model", ["all 5 channels", "without RPM and gear"], horizontal=True)
    tname = TRANSFER if channels_choice == "all 5 channels" else TRANSFER_NO_CAR
    _, tcfg, _, tmet = run(tname)
    l, r = st.columns([3, 2])
    with l:
        st.plotly_chart(transfer_fig(tmet["transfer_breakdown"],
                                     f"New-car laps: accuracy {tmet['test_transfer']['accuracy'] * 100:.1f}% "
                                     f"(vs {tmet['test']['accuracy'] * 100:.1f}% on normal held-out races)"),
                        width="stretch")
    with r:
        st.markdown("**Try one lap in the new car**")
        movers = {b["driver"]: b for b in tmet["transfer_breakdown"]}
        d = st.selectbox("driver who changed team", sorted(movers), index=sorted(movers).index("HAM"),
                         format_func=lambda d: f"{d} · {names[d]} ({movers[d]['old_team']} → {movers[d]['new_team']})")
        nl = meta[(tr_split == "test_transfer") & (meta.driver == d).values]
        rl = nl.drop_duplicates(["weekend", "session"]).sort_values(["year", "event"])
        race_keys = list(zip(rl.weekend, rl.session))
        rk = st.selectbox("race in the new car", race_keys,
                          index=race_keys.index(("2025-Qatar Grand Prix", "R")) if d == "HAM" else 0,
                          format_func=lambda k: k[0] + (" (sprint)" if k[1] == "S" else ""))
        laps = nl[(nl.weekend == rk[0]) & (nl.session == rk[1])].sort_values("lap_number")
        # everyone the model saw in this team's car during training (any season), as in transfer_breakdown()
        seen = meta[np.isin(tr_split, ["train", "val"])]
        car_mates = set(seen[seen.team.map(canon) == canon(laps.team.iat[0])].driver) - {d}
        race_pred = np.array(tcfg["classes"])[predict(tname, laps.index.values).argmax(1)]
        typical = np.flatnonzero(np.isin(race_pred, list(car_mates)))
        lap_no = st.selectbox("lap ", laps.lap_number.astype(int), index=int(typical[0]) if len(typical) else 0)
        i = int(laps.index[laps.lap_number == lap_no][0])
        lap = meta.iloc[i]
        st.caption(f"In this race {np.mean(race_pred == d):.0%} of {d}'s laps are recognised as {d}, "
                   f"{np.isin(race_pred, list(car_mates)).mean():.0%} as a driver of this car.")
        p = predict(tname, i)[0]
        st.plotly_chart(guess_fig(p, tcfg["classes"], d, car_mates, f"{d}'s lap {lap_no} in the {lap.team}",
                                  mate_tag="drove this car"),
                        width="stretch")
        st.caption(f"Orange = drove a {canon(lap.team)} in the training data: {', '.join(sorted(car_mates))}.")
        verdict(tcfg["classes"][int(np.argmax(p))], d, car_mates,
                f"who drove a {canon(lap.team)} in the training data")
        mates = teammates(lap.year, lap.team, d)
    o = meta[(meta.weekend == lap.weekend) & (meta.session == lap.session) & meta.driver.isin(mates)]
    if len(o):
        mate = o.driver.value_counts().index[0]
        o = o[o.driver == mate]
        if len(o):
            j = int(o.index[np.argmin(np.abs(o.lap_number.values - lap.lap_number))])
            st.markdown(f"**{d} vs. new teammate {mate}, same race, same car**: speed, gear and RPM traces "
                        f"largely coincide: they are shaped by the car, and that is what the model latches on to.")
            st.plotly_chart(telemetry_fig([(f"{d} lap {lap_no}", i, BLUE),
                                           (f"{mate} lap {int(meta.lap_number.iat[j])}", j, ORANGE)]),
                            width="stretch")

# ---- tab 3: results
with tab_results:
    chance = 100 / len(classes)
    a, b = st.columns(2)
    with a:
        st.plotly_chart(bar_fig(models_df.model, models_df.accuracy, "Model comparison, held-out weekends (one lap)",
                                err=models_df["std"], chance=chance), width="stretch")
        st.plotly_chart(bar_fig(unseen_df.model, unseen_df.accuracy, "Circuits never seen in training "
                                "(Imola, Las Vegas, Monza)", chance=chance, height=200), width="stretch")
    with b:
        st.plotly_chart(bar_fig(ablation_df.channels, ablation_df.accuracy, "Channel ablation (CNN): "
                                "RPM alone beats all driver inputs", chance=chance), width="stretch")
        st.markdown("- **44%** of the CNN's mistakes name the **teammate** (same car).\n"
                    "- When the team is right, the driver is right **97%** of the time.\n"
                    "- Saliency share: RPM 43%, speed 25%, throttle 16%, gear 15%, brake 2%.")
    p = full_preds()
    st.plotly_chart(confusion_fig(p), width="stretch")
    with st.expander("Per-driver accuracy and saliency figures from the report"):
        acc = p.assign(ok=p.driver == p.pred).groupby("driver").ok.mean().sort_values(ascending=False) * 100
        st.plotly_chart(bar_fig(acc.index, acc.values, "Per-driver accuracy (CNN, held-out weekends)",
                                chance=chance, height=720), width="stretch")
        figs = RUNS / FULL / "figures"
        st.image(str(figs / "saliency_overview.png"))
        st.image(str(figs / "saliency_track_Monte Carlo.png"))

# ---- tab 4: preprocessing
with tab_data:
    st.markdown("""
**Source:** the free [OpenF1 API](https://openf1.org), every race and sprint of 2023–2026 (93 races, 24 sprints).
Telemetry arrives at about **4 Hz**: one sample every ≈14 m of track, and the brake is only on/off.

**Cleaning:** drop lap 1, pit-in/out laps, wet tyres, and laps slower than 107% of the median (safety car,
traffic, mistakes). Reject laps with gaps > 2 s.

**Alignment:** integrate speed to get distance, then resample every channel on **300 points equally spaced
in distance**. Every lap becomes a `5 × 300` tensor aligned by *position on track*, not time.

**Splits without leakage:** consecutive laps of a race are nearly identical, so whole **race weekends** (or whole
**circuits**) are held out. A random split by lap would massively overestimate accuracy.
""")
    st.markdown("Below: one lap of each of the 5 input channels, after resampling (the exact tensor the CNN sees, "
                "before dividing each channel by a fixed constant).")
    i0 = int(test_ix[0])
    st.plotly_chart(telemetry_fig([(f"{meta.driver.iat[i0]} · {meta.event.iat[i0]} {meta.year.iat[i0]}", i0, BLUE)]),
                    width="stretch")
