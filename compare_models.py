"""MLP vs LSTM vs CNN-LSTM multi-step forecasting of environmental variables (SOLETE weather station) for a
Dual Prediction Scheme (DPS). Baselines: persistence, seasonal persistence (24 h) and, with --clock,
climatology. --clock: the sensor node knows the timestamp -> inputs also get sin/cos hour and day-of-year.
Without --clock the model sees only the last L samples of the variable (regular sampling assumed).

This process: data prep, torch training, ONNX export, float evaluation.
TF part (onnx2tf, TFLite int8, evaluation) runs in tf_convert.py as a separate process
(torch + tensorflow in one process -> LLVM conflict). Torch is imported lazily so that
tf_convert.py can import the numpy-only helpers from here.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

L, H = 24, 24                  # history length, forecast horizon [h]
NF = 1                         # per-step features: z (+4 time features with --clock, see set_clock)
EPS_LIST = (0.02, 0.05, 0.10)  # DPS threshold as fraction of the variable's range
OUT = Path(__file__).with_name("out")
# physically valid range per column; values outside are sensor errors -> NaN -> interpolated
VALID = {"TEMPERATURE[degC]": (-30, 40), "HUMIDITY[%]": (0.05, 1.0), "Pressure[mbar]": (950, 1050),
         "WIND_SPEED[m1s]": (0, 40), "GHI[kW1m2]": (0, 1.4)}
TARGETS = list(VALID)
# SOLETE_Pombo_60min.h5 from DTU Data (doi:10.11583/DTU.17040767), downloaded on first use into data/.
# v3 (current) has a broken pressure column (almost always exactly 1000 mbar); v2 still has the real
# pressure signal, so pressure is taken from v2 and everything else from v3.
DATA = Path(__file__).with_name("data")
DATASETS = {"v3": ("https://ndownloader.figshare.com/files/40097800", "c0795d19ea933fec892271d90f6cedb4"),
            "v2": ("https://ndownloader.figshare.com/files/33953186", "b03926291f956b3d40d9799802679c5e"),
            # 5 min files of the same versions (DPS_STEP=10min)
            "v3_5min": ("https://ndownloader.figshare.com/files/40097797", "475f6f2a96e430cdb340cf4aba49f16e"),
            "v2_5min": ("https://ndownloader.figshare.com/files/33953192", "d5beb0104a74e03526b6896c3c7c0c16")}
SOURCE = {"Pressure[mbar]": "v2"}   # default v3
# exact placeholder values the logger writes instead of a measurement -> NaN -> interpolated
# (v2 pressure: 1000 = no reading, 2000/3000 = same with a +1000 offset at 00:00)
MISSING = {"Pressure[mbar]": (1000.0, 2000.0, 3000.0)}
# max |value - centred 5 h median|; larger = 1 h spike (hour partly filled with a placeholder) -> NaN
SPIKE = {"Pressure[mbar]": 3.0}
# (value, min hours): a run of exactly this value lasting >= min hours is a stuck sensor -> NaN -> interpolated
STUCK = {}
BASELINES = ("persistence", "seasonal24")
CLOCK = False
MODELS = ("mlp", "lstm", "cnn_lstm")

# Second dataset (generalisation check): DPS_DATASET=jena -> Jena Climate 2009-2016 (Max Planck Institute for
# Biogeochemistry, Jena, DE; 10 min, here hourly means). No GHI. Results go to out/jena/. Set as an environment
# variable so that the tf_convert.py subprocess and the multiprocessing workers see the same dataset.
DATASET = os.environ.get("DPS_DATASET", "solete")
# Sampling step: DPS_STEP=10min -> 10 min grid, the finest step all three datasets share (Jena 10 min, SOLETE 5 min,
# NREL 1 min). L and H stay 24 steps (= 4 h at 10 min), so the networks and their inference cost are unchanged;
# results go to out/<dataset>/clock_10min. DPS_STEP=20min works the same way (L = H = 24 steps = 8 h, resampled
# from the same 5 / 10 min files, results in clock_20min). Default 1h.
STEP = os.environ.get("DPS_STEP", "1h")
STEPS_PER_H = {"1h": 1, "20min": 3, "10min": 6}.get(STEP)
if STEPS_PER_H is None:
    raise SystemExit(f"unknown DPS_STEP={STEP!r} (1h | 20min | 10min)")
JENA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
# Jena column -> SOLETE column name (so dps_live.VARS / long_horizon work unchanged); rh in % -> fraction
JENA_COLS = {"T (degC)": "TEMPERATURE[degC]", "rh (%)": "HUMIDITY[%]", "p (mbar)": "Pressure[mbar]",
             "wv (m/s)": "WIND_SPEED[m1s]"}
# Third dataset: DPS_DATASET=nrel -> NREL (since 2025: National Laboratory of the Rockies) Solar Radiation
# Research Laboratory, Baseline Measurement System (BMS), Golden, Colorado, 1829 m a.s.l., semi-arid; 1 min data
# 2019-2022, here hourly means. Same five targets as SOLETE (incl. GHI), very different climate. MIDC data API,
# one request per month (~64 MB), reduced to hourly right away and cached per month in data/nrel_bms/.
NREL_API = "https://midcdmz.nlr.gov/apps/data_api.pl?site=BMS&begin={}&end={}"
NREL_YEARS = range(2019, 2023)
# SOLETE column -> BMS candidates (first present wins; instruments differ over the years)
NREL_COLS = {"TEMPERATURE[degC]": ("Tower Dry Bulb Temp [deg C]", "Deck Dry Bulb Temp [deg C]"),
             "HUMIDITY[%]": ("Tower RH [%]", "Deck RH [%]"),
             "Pressure[mbar]": ("Station Pressure [mBar]",),
             "WIND_SPEED[m1s]": ("Avg Wind Speed @ 33ft [m/s]", "Avg Wind Speed @ 22ft [m/s]"),   # 33 ft = 10 m
             "GHI[kW1m2]": ("Global CMP22 (vent/cor) [W/m^2]", "Global PSP (vent/cor) [W/m^2]")}
if DATASET == "jena":
    OUT = OUT / "jena"
    # station at ~155 m a.s.l. -> station pressure ~990 mbar; 1000.0 is a real value here (no placeholders)
    VALID = {"TEMPERATURE[degC]": (-30, 40), "HUMIDITY[%]": (0.05, 1.0), "Pressure[mbar]": (900, 1050),
             "WIND_SPEED[m1s]": (0, 40)}
    TARGETS = list(VALID)
    MISSING, SPIKE = {}, {}
    MODELS = ("mlp", "lstm")      # CNN-LSTM is not part of the chapter
elif DATASET == "nrel":
    OUT = OUT / "nrel"
    # station pressure at 1829 m ~ 820 mbar
    VALID = {"TEMPERATURE[degC]": (-35, 40), "HUMIDITY[%]": (0.01, 1.0), "Pressure[mbar]": (780, 850),
             "WIND_SPEED[m1s]": (0, 40), "GHI[kW1m2]": (0, 1.4)}
    TARGETS = list(VALID)
    MISSING, SPIKE = {}, {}
    # cup anemometer iced up in snow storms: hourly mean exactly 0 m/s for up to 91 h (Oct 2019, Oct 2020)
    STUCK = {"WIND_SPEED[m1s]": (0.0, 6)}
    MODELS = ("mlp", "lstm")
elif DATASET != "solete":
    raise SystemExit(f"unknown DPS_DATASET={DATASET!r} (solete | jena | nrel)")
# Residual output (DPS_RESID=1, reviewer M1): the network predicts z[t+k] - z[t-1] and the forecast is the last
# input value plus the network output, so the plan is anchored on the value of the last sample (k = 1 can reproduce
# persistence exactly). Models and results go to out/<dataset>/clock_resid[...].
RESID = os.environ.get("DPS_RESID", "0") == "1"
# Training-data ablation (DPS_TRAIN_HOURS=n, reviewer M7): train only on the last n hours of the training part;
# the range s (eps unit), the validation and the test part are unchanged. Output tree gets the suffix _tr<n>.
TRAIN_HOURS = int(os.environ.get("DPS_TRAIN_HOURS", "0"))
CNN_CH, CNN_K, CNN_S = 16, 3, 2  # CNN-LSTM front end: Conv1d channels, kernel, stride (pad 1 -> L/2 steps)


def set_hist(n):
    """History length L [h] (--hist). L != 24 -> separate output tree (out/<clock>_L<n>)."""
    global L
    L = n


def set_clock(on):
    """Switch between value-only inputs and value + time features (sensor node has a timestamp)."""
    global CLOCK, NF, BASELINES
    CLOCK = on
    NF = 5 if on else 1
    BASELINES = ("persistence", "seasonal24", "climatology") if on else ("persistence", "seasonal24")


# ---------------------------------------------------------------- data
def fetch(version):
    """Path to SOLETE_Pombo_60min.h5 of the given DTU Data version; downloads it once (md5-checked)."""
    url, md5 = DATASETS[version]
    path = DATA / (f"SOLETE_Pombo_5min_{version[:2]}.h5" if version.endswith("_5min") else
                   f"SOLETE_Pombo_60min_{version}.h5")
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"downloading SOLETE {version} -> {path}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
        if hashlib.md5(raw).hexdigest() != md5:
            raise SystemExit(f"md5 mismatch for {url}")
        path.write_bytes(raw)
    return path


def fetch_jena():
    """Hourly CSV of Jena Climate 2009-2016 (columns renamed to the SOLETE names); built once from the zip."""
    path = DATA / ("jena_climate_hourly.csv" if STEP == "1h" else "jena_climate_10min.csv")
    if not path.exists():
        import io
        import zipfile
        DATA.mkdir(exist_ok=True)
        print(f"downloading Jena Climate -> {path}", flush=True)
        req = urllib.request.Request(JENA_URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open("jena_climate_2009_2016.csv"))
        df.index = pd.to_datetime(df.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
        df = df[list(JENA_COLS)].rename(columns=JENA_COLS)
        df["HUMIDITY[%]"] /= 100.0
        df["WIND_SPEED[m1s]"] = df["WIND_SPEED[m1s]"].where(df["WIND_SPEED[m1s]"] >= 0)   # -9999 = no reading
        df = df.sort_index()
        df = df[~df.index.duplicated()]
        # a 10 min stamp belongs to the interval ending at it -> hourly mean of (t-1h, t], labelled t
        df.resample(STEP, closed="right", label="right").mean().to_csv(path)
    return path


def _nrel_month(y, m):
    """One month of BMS 1 min data -> 10 min means of the NREL_COLS (SOLETE names, units as SOLETE)."""
    import io
    import calendar
    path = DATA / "nrel_bms10" / f"{y}{m:02d}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    url = NREL_API.format(f"{y}{m:02d}01", f"{y}{m:02d}{calendar.monthrange(y, m)[1]:02d}")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                raw = r.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(30)
    df = pd.read_csv(io.BytesIO(raw))
    # MST = local standard time (UTC-7, no DST) as HHMM; a 1 min value belongs to the minute ending at it
    t = (pd.to_datetime(df["Year"].astype(str), format="%Y") + pd.to_timedelta(df["DOY"] - 1, "D") +
         pd.to_timedelta(df["MST"] // 100, "h") + pd.to_timedelta(df["MST"] % 100, "min"))
    out = pd.DataFrame(index=pd.DatetimeIndex(t))
    for col, cands in NREL_COLS.items():
        c = next((c for c in cands if c in df.columns), None)
        out[col] = df[c].to_numpy(float) if c else np.nan
    out["HUMIDITY[%]"] /= 100.0
    out["GHI[kW1m2]"] = out["GHI[kW1m2]"].clip(lower=0) / 1000.0     # night offsets of the pyranometer -> 0
    out = out[out.index.notna()].sort_index()
    out = out[~out.index.duplicated()]
    # 10 min block = stamps h:00 .. h:09 etc., so every block (and hour) lies inside the requested month
    h = out.resample("10min", closed="left", label="left").mean()
    h = h[(h.index.year == y) & (h.index.month == m)]
    path.parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(path)
    print(f"  NREL BMS {y}-{m:02d}: {len(df)} rows, {int(h.notna().all(axis=1).sum())}/{len(h)} complete 10 min blocks",
          flush=True)
    return h


def fetch_nrel():
    """Hourly CSV of NREL SRRL BMS for NREL_YEARS (columns renamed to the SOLETE names); built once."""
    path = DATA / ("nrel_bms_hourly.csv" if STEP == "1h" else "nrel_bms_10min.csv")
    if not path.exists():
        print(f"downloading NREL SRRL BMS {NREL_YEARS.start}-{NREL_YEARS.stop - 1} -> {path}", flush=True)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:      # 4 months at a time (each request ~64 MB, server-side slow)
            df = pd.concat(list(ex.map(lambda ym: _nrel_month(*ym), [(y, m) for y in NREL_YEARS for m in range(1, 13)])))
        if STEP == "1h":                   # hour h = 10 min blocks h:00 .. h:50
            df = df.resample("1h", closed="left", label="left").mean()
        df.to_csv(path)
    return path


def data_path(col, data=None):
    """--data overrides the download (same file for every column)."""
    if data:
        return Path(data)
    if DATASET == "nrel":
        return fetch_nrel()
    return fetch_jena() if DATASET == "jena" else fetch(SOURCE.get(col, "v3") + ("" if STEP == "1h" else "_5min"))


def load(path, col):
    df = pd.read_hdf(path) if str(path).endswith(".h5") else pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.sort_index()                       # SOLETE h5: datetime index, rows NOT in time order
    df = df[~df.index.duplicated()]
    s = df[col].astype(float)
    if col in MISSING:   # hourly means: the hour before/after a placeholder run is a blend -> drop it too
        bad = s.isin(MISSING[col])
        s = s.mask(bad | bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False))
    if col in STUCK:
        v, n = STUCK[col]
        n *= STEPS_PER_H                       # STUCK is given in hours
        eq = s == v
        run = eq.groupby((~eq).cumsum()).transform("sum")
        s = s.mask(eq & (run >= n))
    lo, hi = VALID.get(col, (-np.inf, np.inf))
    s = s.where((s >= lo) & (s <= hi))
    if col in SPIKE:
        s = s.mask((s - s.rolling(5, center=True, min_periods=3).median()).abs() > SPIKE[col])
    # enforce a regular hourly grid; gaps and invalid values are interpolated
    s = s.resample(STEP).mean().interpolate(limit_direction="both")
    if STEP != "1h":   # same length for every dataset at 10 min: the last 15 months (= all of SOLETE)
        s = s[s.index > s.index[-1] - pd.DateOffset(months=15)]
    return s


def unit(col):
    return col[col.find("[") + 1:col.rfind("]")].replace("1", "/") if "[" in col else ""


def prepare(path, col):
    s = load(path, col)
    idx = s.index
    y = s.to_numpy(np.float32)
    n = len(y)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    split = (n_tr, n_tr + n_va)               # train [0,n_tr), val [n_tr,n_tr+n_va), test rest
    # z = (y - lo) / scale, lo/hi = train 0.1/99.9th percentile (robust range, also the DPS eps unit)
    lo, hi = (float(v) for v in np.percentile(y[:n_tr], [0.1, 99.9]))
    scale = max(hi - lo, 1e-6)
    z = ((y - lo) / scale).astype(np.float32)

    h, doy, mon = idx.hour.to_numpy(), idx.day_of_year.to_numpy(), idx.month.to_numpy()
    hf = h + idx.minute.to_numpy() / 60.0      # == h on the hourly grid
    T = np.stack([np.sin(2 * np.pi * hf / 24), np.cos(2 * np.pi * hf / 24),
                  np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1).astype(np.float32)
    # climatology: mean z per (month, hour) on train; months missing in train -> hour mean
    cl = pd.DataFrame({"z": z[:n_tr], "m": mon[:n_tr], "h": h[:n_tr]})
    tab = cl.groupby(["m", "h"]).z.mean().unstack().reindex(range(1, 13)).fillna(cl.groupby("h").z.mean())
    clim = tab.to_numpy(np.float32)[mon - 1, h]
    # F = per-step model input; without a clock the timestamp only orders the data / builds the grid
    F = np.concatenate([z[:, None], T], 1) if CLOCK else z[:, None]
    return dict(idx=idx, y=y, z=z, F=F, clim=clim, split=split, lo=lo, scale=scale, col=col, unit=unit(col))


def windows(d, t_from, t_to):
    """Samples whose forecast window t..t+H-1 lies in [t_from, t_to); X = last L input steps."""
    z, F = d["z"], d["F"]
    ts = np.arange(max(t_from, L), t_to - H + 1)
    X = np.stack([F[t - L:t] for t in ts])
    Y = np.stack([z[t:t + H] for t in ts])
    return X, Y, ts


def last_z(X):
    """Last input value z[t-1] of windows X [N, L, NF] (or one window [L, NF]); 0 without residual output."""
    X = np.asarray(X)
    if not RESID:
        return np.zeros(X.shape[:-2] + (1,), np.float32)
    return X[..., -1, :1].astype(np.float32)


def out_dir(col, seed):
    return OUT / (("clock" if CLOCK else "noclock") + ("_resid" if RESID else "") + ("" if L == 24 else f"_L{L}") +
                  ("" if STEP == "1h" else f"_{STEP}") + (f"_tr{TRAIN_HOURS}" if TRAIN_HOURS else "")) / "".join(c for c in col.split("[")[0] if c.isalnum()) / f"seed{seed}"


# ---------------------------------------------------------------- metrics + baselines (numpy only)
def mae(z_hat, ts, d):
    """MAE in the variable's unit; returns (all horizons, h=1)."""
    tt = ts[:, None] + np.arange(H)
    err = np.abs(z_hat * d["scale"] + d["lo"] - d["y"][tt])
    return float(err.mean()), float(err[:, 0].mean())


def baseline(name, d):
    """(batch predictor X, ts -> z_hat[N,H], one-step predictor x, t -> z_hat) for DPS."""
    if name == "persistence":
        return lambda X, ts: np.repeat(X[:, -1:, 0], H, 1), lambda x, t: x[-1, 0]
    if name == "seasonal24":     # y(t+h-24) = last 24 h of the history window (needs H == 24 <= L)
        assert H == 24 <= L
        return lambda X, ts: X[:, L - 24:, 0].copy(), lambda x, t: x[L - 24, 0]
    c = d["clim"]                # needs the timestamp (month, hour) -> only with --clock
    return lambda X, ts: c[ts[:, None] + np.arange(H)], lambda x, t: c[t]


def dps(predict1, d, t_from, t_to, eps):
    """Simulate DPS: sensor and sink share a z buffer; sensor transmits when |y - y_hat| > eps*range.
    predict1(x[L,NF], t) -> z_hat for hour t. Returns (tx %, reconstruction MAE in unit, tx hours
    relative to t_from - for the block bootstrap in summarize)."""
    z, y, F = d["z"], d["y"], d["F"]
    Fb = F.copy()                # shared buffer; column 0 = z, time columns are known to both sides
    tx, err = [], 0.0
    for t in range(t_from, t_to):
        x = Fb[t - L:t]
        z_hat = float(predict1(x, t))
        e = abs(y[t] - (z_hat * d["scale"] + d["lo"]))
        if e > eps * d["scale"]:
            tx.append(t - t_from)
            Fb[t, 0] = z[t]
        else:
            Fb[t, 0] = z_hat
            err += e
    n = t_to - t_from
    return 100.0 * len(tx) / n, float(err / n), tx


def cnn_steps():
    return (L + 2 - CNN_K) // CNN_S + 1


def macs(name):
    hid = 32
    if name == "mlp":
        return L * NF * 64 + 64 * 64 + 64 * H
    if name == "cnn_lstm":
        T = cnn_steps()
        return T * CNN_K * NF * CNN_CH + T * 4 * hid * (CNN_CH + hid) + hid * H
    return L * 4 * hid * (NF + hid) + hid * H


def eval_sets(d):
    """Validation and test sets: (X, ts, t_from, t_to). Model choice is made on 'val' only."""
    n_tr, n_va = d["split"]
    out = {}
    for split, (a, b) in {"val": (n_tr, n_va), "test": (n_va, len(d["y"]))}.items():
        X, _, ts = windows(d, a, b)
        out[split] = (X, ts, a, b)
    return out


def score(z_hat, predict1, d, ts, t_from, t_to):
    return {"mae": mae(z_hat, ts, d), "dps": {str(e): dps(predict1, d, t_from, t_to, e) for e in EPS_LIST}}


# ---------------------------------------------------------------- torch
def build(name):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(L * NF, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                     nn.Linear(64, H))

        def forward(self, x):            # x: [B, L*NF] (flattened outside -> plain 2D graph)
            return self.net(x)

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(NF, 32, batch_first=True)
            self.fc = nn.Linear(32, H)

        def forward(self, x):            # x: [B, L, NF]
            return self.fc(self.lstm(x)[0][:, -1])

    class CNNLSTM(nn.Module):
        """Conv1d (stride 2 -> L/2 steps) + ReLU in front of the LSTM: local patterns, half the LSTM steps."""
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(NF, CNN_CH, CNN_K, stride=CNN_S, padding=1)
            self.lstm = nn.LSTM(CNN_CH, 32, batch_first=True)
            self.fc = nn.Linear(32, H)

        def forward(self, x):            # x: [B, L, NF]
            c = self.conv(x.transpose(1, 2)).relu().transpose(1, 2)
            return self.fc(self.lstm(c)[0][:, -1])

    return {"mlp": MLP, "lstm": LSTM, "cnn_lstm": CNNLSTM}[name]()


def model_input(name, X):
    return X.reshape(len(X), -1) if name == "mlp" else X


def train(name, seed, Xtr, Ytr, Xva, Yva, epochs=300, patience=25):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # train on GPU; eval/export on CPU (1-sample DPS calls)
    torch.manual_seed(seed)
    model = build(name).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tX, tY = torch.tensor(model_input(name, Xtr), device=dev), torch.tensor(Ytr, device=dev)
    vX, vY = torch.tensor(model_input(name, Xva), device=dev), torch.tensor(Yva, device=dev)
    loss_fn = lambda p, y: ((p - y) ** 2).mean()    # MSE in z (= unit / range)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for ep in range(epochs):
        model.train()
        for i in torch.randperm(len(tX), device=dev).split(128):
            opt.zero_grad()
            loss_fn(model(tX[i]), tY[i]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(vX), vY).item()
        if v < best:
            best, best_state, bad = v, {kk: vv.clone() for kk, vv in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    print(f"[seed {seed}] [{name}] epochs={ep + 1} best val loss={best:.5f} ({dev}, {time.time() - t0:.0f} s)", flush=True)
    return model.cpu().eval()


def run_seed(d, seed, out):
    import torch
    import onnx
    import onnxsim
    out.mkdir(parents=True, exist_ok=True)
    n_tr, n_va = d["split"]
    Xtr, Ytr, _ = windows(d, max(0, n_tr - TRAIN_HOURS * STEPS_PER_H) if TRAIN_HOURS else 0, n_tr)
    Xva, Yva, _ = windows(d, n_tr, n_va)
    sets = eval_sets(d)
    print(f"[seed {seed}] training windows: {len(Xtr)}" + (" (residual output)" if RESID else ""), flush=True)

    prev = out / "torch_results.json"         # --models subset: keep the other models' entries
    res = json.loads(prev.read_text()) if prev.exists() else {}
    res |= {"col": d["col"], "unit": d["unit"], "lo": d["lo"], "scale": d["scale"], "clock": CLOCK, "nf": NF,
            "L": L, "n_tr": n_tr, "n_va": n_va, "n": len(d["y"])}
    for b in BASELINES:
        batch, one = baseline(b, d)
        res[b] = {"torch": {s: score(batch(X, ts), one, d, ts, a, bb) for s, (X, ts, a, bb) in sets.items()}}
    rng = np.random.default_rng(seed)
    calib = Xtr[rng.choice(len(Xtr), 500, replace=False)]   # int8 calibration: train only

    for name in MODELS:
        model = train(name, seed, Xtr, Ytr - last_z(Xtr), Xva, Yva - last_z(Xva))
        with torch.no_grad():
            pred1 = lambda x, t: model(torch.tensor(model_input(name, x[None])))[0, 0].item() + float(last_z(x)[0])
            res[name] = {"params": sum(p.numel() for p in model.parameters()), "macs": macs(name), "torch": {
                s: score(model(torch.tensor(model_input(name, X))).numpy() + last_z(X), pred1, d, ts, a, b)
                for s, (X, ts, a, b) in sets.items()}}
        np.save(out / f"calib_{name}.npy", model_input(name, calib))
        if name != "mlp":    # weights for native Keras rebuild in tf_convert.py
            sd = {kk: v.numpy() for kk, v in model.state_dict().items()}
            np.savez(out / f"{name}_weights.npz", **{kk.replace(".", "_"): v for kk, v in sd.items()})
        if name == "cnn_lstm":
            continue
        onnx_path = out / f"{name}.onnx"
        torch.onnx.export(model, torch.tensor(model_input(name, Xtr[:1])), onnx_path, input_names=["input"],
                          output_names=["output"], opset_version=17, dynamo=False)
        # fold dynamic Shape/Expand of LSTM h0/c0 (onnx2tf cannot convert it)
        onnx.save(onnxsim.simplify(onnx.load(onnx_path))[0], onnx_path)
    (out / "torch_results.json").write_text(json.dumps(res, indent=1))


def summarize(col, seeds):
    R = [json.loads((out_dir(col, s) / "results.json").read_text()) for s in seeds]
    u = R[0]["unit"]
    models = [m for m in MODELS if m in R[0]]
    rows = [(b, b, "torch") for b in BASELINES] + \
           [(f"{m} {v}", m, v) for m in models for v in ("torch", "f32", "i8")]
    print(f"\n##### {col}  range = {R[0]['scale']:.3f} {u} (eps unit)  clock={CLOCK}  L={L} h")
    for split in ("val", "test"):
        print(f"\n=== {split.upper()}: mean +- std over seeds {seeds} ===")
        print(f"{'model':<17}{'MAE 24h ' + u:>18}{'MAE h=1 ' + u:>18}" +
              "".join(f"{'tx% eps=' + str(round(e * 100)) + '%':>14}" for e in EPS_LIST))
        for lbl, m, v in rows:
            a = np.array([[r[m][v][split]["mae"][0], r[m][v][split]["mae"][1]] +
                          [r[m][v][split]["dps"][str(e)][0] for e in EPS_LIST] for r in R])
            mu, sd = a.mean(0), a.std(0)
            print(f"{lbl:<17}" + "".join(f"{mu[i]:>11.3f}+-{sd[i]:.3f}" for i in range(2)) +
                  "".join(f"{mu[i]:>9.1f}+-{sd[i]:.1f}" for i in range(2, a.shape[1])))
        tx = lambda r, m, v, e: r[m][v][split]["dps"][str(e)][0]
        best_b = lambda r, e: min(tx(r, b, "torch", e) for b in BASELINES)
        print(f"best baseline in DPS (seed 0): " +
              ", ".join(min(BASELINES, key=lambda b: tx(R[0], b, "torch", e)) for e in EPS_LIST))
        for m in models:
            beat = [sum(tx(r, m, "i8", e) < best_b(r, e) for r in R) for e in EPS_LIST]
            print(f"{m.upper()} int8 lower tx than best baseline: {beat} of {len(R)} seeds (eps 2/5/10 %)")
        for i, a in enumerate(models):
            for b in models[:i]:
                wins = [sum(tx(r, a, "i8", e) < tx(r, b, "i8", e) for r in R) for e in EPS_LIST]
                print(f"{a.upper()} int8 lower tx than {b.upper()} int8: {wins} of {len(R)} seeds (eps 2/5/10 %)")
    stats(R, seeds)
    r = R[0]
    print("\n=== Size / compute ===")
    for m in models:
        print(f"{m:<9} params={r[m]['params']} MACs={r[m]['macs']} f32={r[m]['f32']['kb']:.1f} kB "
              f"int8={r[m]['i8']['kb']:.1f} kB ops={','.join(r[m]['i8']['ops'])}")


def tx_mask(r, m, v, split, e):
    """0/1 per DPS hour of split (needs tx hours stored by dps())."""
    a, b = (r["n_tr"], r["n_va"]) if split == "val" else (r["n_va"], r["n"])
    mk = np.zeros(b - a)
    mk[r[m][v][split]["dps"][str(e)][2]] = 1
    return mk


def block_bootstrap(diff, block=24, reps=2000, seed=0):
    """Moving-block bootstrap of mean(diff) over hours (autocorrelated). Returns (lo, hi) 95 % CI, two-sided p."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    nb = -(-n // block)
    starts = rng.integers(0, n - block + 1, (reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    bs = diff[idx].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def best_baseline(R, e):
    """Baseline with the lowest mean VAL tx (chosen on val, then also used on test)."""
    return min(BASELINES, key=lambda b: np.mean([r[b]["torch"]["val"]["dps"][str(e)][0] for r in R]))


def stats(R, seeds):
    """Paired comparisons of int8 models vs best baseline and vs each other, eps 2/5/10 %.
    Wilcoxon signed-rank over seeds (n=5 -> min two-sided p = 0.0625!) and a 24 h moving-block bootstrap
    over hours of the seed-averaged tx indicator (difference in percentage points, A - B < 0 = A better)."""
    from scipy.stats import wilcoxon
    if len(R[0]["persistence"]["torch"]["val"]["dps"][str(EPS_LIST[0])]) < 3:
        return
    models = [m for m in MODELS if m in R[0]]
    for split in ("val", "test"):
        print(f"\n=== {split.upper()}: paired tests, tx(A) - tx(B) [p.b.], Wilcoxon over seeds, 24h block bootstrap ===")
        for e in EPS_LIST:
            bb = best_baseline(R, e)
            pairs = [(m, "i8", bb, "torch") for m in models] + \
                    [(a, "i8", b, "i8") for i, a in enumerate(models) for b in models[:i]]
            for A, va, B, vb in pairs:
                da = np.array([r[A][va][split]["dps"][str(e)][0] - r[B][vb][split]["dps"][str(e)][0] for r in R])
                pw = wilcoxon(da).pvalue if len(R) > 1 and np.any(da != 0) else float("nan")
                ma = np.mean([tx_mask(r, A, va, split, e) for r in R], 0)
                mb = np.mean([tx_mask(r, B, vb, split, e) for r in R], 0)
                lo, hi, pb = block_bootstrap(100 * (ma - mb))
                print(f"eps={round(e * 100):>2}%  {A + ' ' + va:<13} vs {B + ' ' + vb:<18} "
                      f"diff={da.mean():+6.2f} (seeds A<B {int((da < 0).sum())}/{len(R)}, Wilcoxon p={pw:.3f})  "
                      f"bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}] p={pb:.3f}")


def overview(cols, seeds, e=0.10):
    """One table across targets: mean int8 tx % at eps (VAL picks the baseline; TEST for checking)."""
    print(f"\n##### OVERVIEW  L={L} h clock={CLOCK} seeds={seeds}  tx % (int8, mean over seeds), eps={round(e * 100)} %")
    rows = []
    for col in cols:
        R = [json.loads((out_dir(col, s) / "results.json").read_text()) for s in seeds]
        bb = best_baseline(R, e)
        g = lambda m, v, sp: np.mean([r[m][v][sp]["dps"][str(e)][0] for r in R])
        models = [m for m in MODELS if m in R[0]]
        rows.append([col.split("[")[0], bb] + [g(bb, "torch", sp) for sp in ("val", "test")] +
                    [g(m, "i8", sp) for sp in ("val", "test") for m in models])
    hdr = ["target", "best baseline", "base VAL", "base TEST"] + \
          [f"{m} {sp}" for sp in ("VAL", "TEST") for m in models]
    print("".join(f"{h:>14}" for h in hdr))
    for row in rows:
        print(f"{row[0]:>14}{row[1]:>14}" + "".join(f"{v:>14.1f}" for v in row[2:]))
    mu = np.mean([row[2:] for row in rows], 0)
    print(f"{'mean':>14}{'':>14}" + "".join(f"{v:>14.1f}" for v in mu))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="local SOLETE .h5 (datetime index) or CSV with time as first column; "
                                   "default: download from DTU Data into data/")
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--clock", action="store_true", help="sensor knows the timestamp: time features + climatology")
    ap.add_argument("--hist", type=int, default=24, help="history length L [h] (default 24)")
    ap.add_argument("--models", nargs="+", choices=("mlp", "lstm", "cnn_lstm"),
                    help="train only these models; entries of the other models in the seed dirs are kept")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4),
                    help="parallel TF conversion/eval processes (CPU); torch training stays sequential on the GPU")
    args = ap.parse_args()
    set_clock(args.clock)
    set_hist(args.hist)
    if args.models:
        global MODELS
        MODELS = tuple(args.models)

    # tf_convert.py is CPU-bound (1-sample TFLite DPS loop) and writes only into its own seed dir, so the
    # next seed trains on the GPU while up to --jobs TF processes run; threads are split between them.
    tf_env = os.environ | {"TF_NUM_INTRAOP_THREADS": str(max(1, (os.cpu_count() or 4) // args.jobs)),
                           "TF_NUM_INTEROP_THREADS": "1"}
    jobs = []                                    # (Popen, "target seed n")

    def wait_jobs(limit):
        while sum(p.poll() is None for p, _ in jobs) >= limit:
            time.sleep(0.5)

    for col in args.targets:
        path = str(data_path(col, args.data))
        d = prepare(path, col)
        n_tr, n_va = d["split"]
        n = len(d["y"])
        print(f"\n>>> target={col} rows={n} train/val/test={n_tr}/{n_va - n_tr}/{n - n_va}  "
              f"lo={d['lo']:.3f} range={d['scale']:.3f} {d['unit']}", flush=True)
        tf_cmd = [sys.executable, str(Path(__file__).with_name("tf_convert.py")), "--data", path, "--target", col] + (["--clock"] if args.clock else []) + ["--hist", str(L), "--models", *MODELS]
        for seed in args.seeds:
            run_seed(d, seed, out_dir(col, seed))
            wait_jobs(args.jobs)
            jobs.append((subprocess.Popen(tf_cmd + ["--seed", str(seed)], env=tf_env), f"{col} seed {seed}"))   # TF in its own process
    wait_jobs(1)
    failed = [name for p, name in jobs if p.returncode]
    if failed:
        raise SystemExit(f"tf_convert.py failed for: {', '.join(failed)}")
    for col in args.targets:
        summarize(col, args.seeds)
    overview(args.targets, args.seeds)


if __name__ == "__main__":
    main()
