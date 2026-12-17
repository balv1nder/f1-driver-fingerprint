# Identifying F1 drivers from car telemetry

Predict which driver drove a lap from that lap's telemetry (speed, throttle, brake, gear, RPM).
Data: free OpenF1 API (2023 onwards), no login.

## Setup (once)

```bash
cd ~/Documents/CS/DeepLearning/f1-driver-fingerprint
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every new terminal: `source .venv/bin/activate` inside this folder.

## Pipeline

| Step | Command | Time |
|---|---|---|
| 1. Download races + sprints 2023–2026 | `caffeinate -i python download_f1.py` | ~2 h |
| (optional) add qualifying | `caffeinate -i python download_f1.py --sessions Q` | ~1.5 h |
| 2. Check the download | `python check_data.py` | 1 min |
| 3. Build the lap dataset | `python preprocess.py` | ~10 min |
| 4. Baseline (random forest) | `python baseline_rf.py` | few min |
| 5. Deep models | `python train.py --model cnn` / `--model lstm` | 10–40 min each on a Mac |
| 6. Driver vs car | `python train.py --model cnn --channels speed throttle brake` | |
| 7. Unseen circuits | `python train.py --model cnn --split track` | |
| 8. Figures | `python analyze.py runs/<run name>` | 1 min |
| 9. Results table | `python analyze.py --compare` → `results.md` | |

The download can be stopped with Ctrl+C and resumed by running the same command.

## Files

- `download_f1.py`: OpenF1 → `data/raw/<year>/<weekend>/<session>/*.parquet`
- `check_data.py`: completeness and sampling-rate check per session
- `preprocess.py`: clean laps, cut telemetry, resample every lap to 300 points by distance →
  `data/processed/laps_L300.npz`, `laps_meta.parquet`, `track_maps.parquet`
- `common.py`: splits (held-out weekends, held-out circuits), normalisation, metrics
- `models.py`: 1D ResNet (CNN), bidirectional LSTM, small Transformer
- `train.py`, `baseline_rf.py`: training and evaluation → `runs/<name>/`
- `analyze.py`: confusion matrix, per-driver accuracy, saliency maps, results table

## Splits

- `weekend` (default): 20% of race weekends are test, 10% validation, never mixed with training.
  Test also includes qualifying/practice laps of those weekends if downloaded (`test_other`).
- `track`: 20% of circuits are held out entirely.
- `within`: first half of each race trains, second half tests. Only for debugging: it leaks.
- `transfer`: like `weekend`, but every lap a driver did for the team they moved to is held out
  (`test_transfer`); `train.py` then prints, per driver, how often the new-car laps are predicted as
  the driver himself, his new teammate, or someone else.

## Experiments in the report

```bash
python baseline_rf.py
python baseline_rf.py --channels speed throttle brake
python baseline_rf.py --split track
python train.py --model cnn --epochs 15 --seed 0   # also --seed 1, --seed 2
python train.py --model lstm --epochs 15
python train.py --model transformer --epochs 15
python train.py --model cnn --channels speed throttle brake --epochs 15
python train.py --model cnn --channels rpm --epochs 15
python train.py --model cnn --channels throttle brake --epochs 15
python train.py --model cnn --split track --epochs 15
python train.py --model cnn --split transfer --epochs 15
python train.py --model cnn --split transfer --channels speed throttle brake --epochs 15
python analyze.py runs/<run name>     # figures
python analyze.py --compare           # results.md
```

`runs/rf_within_*` is a debugging run on one weekend only (it leaks) and is not used in the report.
The final report is in `report/`.

## Demo

```bash
streamlit run app.py
```

Interactive demo on held-out laps only: pick a lap (or a mystery lap) and see the telemetry, the CNN's top guesses
with and without RPM/gear, saliency on the track map and the whole-race vote; the team-transfer test with live
predictions; the results charts. The video script is in `presentation/SCRIPT.md`.
