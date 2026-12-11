"""Long-horizon forecasting in the Dual Prediction Scheme: hourly (recursive h = 1) vs anchored (plan-based) DPS.

Hourly DPS (what the ESP32 ran so far): every hour both sides run the model on the shared buffer and use
only the h = 1 output; silent hours put the prediction into the buffer, so during silence the model is in
effect applied recursively, which it was not trained for, and 23 of its 24 outputs are discarded.

Anchored DPS (proposed): after every transmission both sides compute the 24 h forecast once (the plan) from
the same buffer. In the following hours the sensor only compares the measurement with plan[k] (the model's
direct h = k+1 output, exactly what it was trained for) and stays silent while |y - plan[k]| <= eps.
A violation -> transmit, both sides re-plan from the updated buffer; plan exhausted after 24 silent
hours -> both re-plan deterministically from the buffer, no transmission. Inference runs only on these
events instead of every hour. The eps guarantee is the same in both modes (every hour outside eps is sent).

Anchored + re-basing ("rebase"): as anchored, but after a transmission both sides shift the plan values of
the preceding silent hours in the buffer by a linear ramp up to the observed offset (see rebase()), so the
model never sees a jump of >= eps in one hour. Found on Jena pressure, where the LSTM re-planned from such a
jump fails again within the plan (anchored 9.7 % messages at eps 10 % vs 2.5 % with re-basing).

Node level (several variables on one node, one packet per hour):
  independent  each variable has its own plan, the packet carries the variables outside eps
  piggyback    when any variable is outside eps the packet carries ALL variables (same radio cost), and all
               of them re-plan from true values

Everything here is bit-exact with TFLite Micro on the ESP32-S3: int8 LSTM and MLP run through tflm_int8.py
with the same int8 buffer / lookup tables as dps_live.py (the hourly LSTM run reproduces the ESP32 tx counts).
Baselines (float): persistence (in DPS = send-on-delta), send-on-delta with linear extrapolation (linex),
NLMS adaptive filter (Santini & Roemer 2006; order and step size chosen on val), seasonal persistence 24 h,
climatology, linear AR-X (ridge, direct multi-output, same inputs as the networks, fitted on train, alpha
chosen on val).

  .venv\\Scripts\\python long_horizon.py              # all variables, 5 seeds, eps 2/5/10 %  -> out/long_horizon.json
  .venv\\Scripts\\python long_horizon.py --quick      # deployed seeds only
"""
import argparse
import json
import time
import zlib
from multiprocessing import Pool

import numpy as np

import compare_models as cm
import tflm_int8
from dps_live import VARS, quant

cm.set_clock(True)
L, H = cm.L, cm.H
SEEDS = (0, 1, 2, 3, 4)
EPS = cm.EPS_LIST
NN = ("lstm", "mlp")
BASE = ("persistence", "linex", "nlms", "seasonal24", "climatology", "linear")
MODEL_FILE = {"lstm": "lstm_native_integer_quant.tflite", "mlp": "mlp_tf/mlp_integer_quant.tflite"}
NODE4 = ("temp", "hum", "pres", "ghi")      # reference node (SHT40, LPS22HB, BH1750): no anemometer
_DATA = {}
_NLMS_HP = {}                                  # var -> (p, mu) chosen on val


def data(var):
    if var not in _DATA:
        col = VARS[var]
        _DATA[var] = cm.prepare(str(cm.data_path(col)), col)
    return _DATA[var]


def deployed_seed(col, model, eps=0.10):
    """Seed with the lowest VAL int8 hourly-DPS tx at eps (same rule as dps_live.select_seed)."""
    tx = [(json.loads((cm.out_dir(col, s) / "results.json").read_text())[model]["i8"]["val"]["dps"][str(eps)][0], s)
          for s in SEEDS]
    return min(tx)[1]


# ------------------------------------------------------------------ forecasters
class Int8Net:
    """int8 network (bit-exact TFLM port). Buffer domain = int8 model input of the z column."""

    def __init__(self, var, model, seed):
        d = data(var)
        self.d, self.name, self.seed = d, model, seed
        self.m = tflm_int8.Model(cm.out_dir(VARS[var], seed) / MODEL_FILE[model])
        si, zi, so, zo = self.m.in_scale, self.m.in_zp, self.m.out_scale, self.m.out_zp
        self.qF = quant(d["F"], si, zi)                       # [n, 5] int8: z + time features
        q = np.arange(-128, 128)
        self.out2in = quant((q - zo) * so, si, zi)
        lo, scale = d["lo"], d["scale"]
        self.val = np.array([float(lo + scale * (int(k) - zo) * so) for k in q])   # == dps_live.Node.value
        self.flat = model == "mlp"
        self.meas = self.qF[:, 0].copy()                      # measurement -> buffer value
        self.macs = cm.macs(model)
        # residual output (cm.RESID): forecast z = z of the last buffer value + network output. Both sides add the
        # two dequantised values in float64 (exact for these int8 grids) and requantise with the same rounding.
        self.resid = cm.RESID
        self.in_z = (q.astype(np.float64) - zi) * si                     # int8 input code -> z
        self.out_z = (q.astype(np.float64) - zo) * so                    # int8 output code -> z (residual)

    def new_buffer(self):
        return self.qF[:, 0].copy()

    def _x(self, buf, ts):
        X = np.stack([self.qF[t - L:t] for t in ts])
        X[:, :, 0] = np.stack([buf[t - L:t] for t in ts])
        return X.reshape(len(ts), -1) if self.flat else X

    def raw(self, buf, ts):
        return self.m.predict(self._x(buf, ts)).astype(np.int8)          # [B, H] int8

    def _resid(self, qlast, qo):
        """Residual output: last buffer code qlast [B] + int8 outputs qo [B, H] -> (values, buffer codes)."""
        z = self.in_z[np.asarray(qlast, np.int64)[:, None] + 128] + self.out_z[qo + 128]
        si, zi = self.m.in_scale, self.m.in_zp
        return self.d["lo"] + self.d["scale"] * z, quant(z, si, zi)

    def plan(self, buf, t):
        """-> (values [H] float64, buffer values [H], int8 outputs [H]) for hours t .. t+H-1."""
        qo = self.raw(buf, [t])[0].astype(np.int64)
        if self.resid:
            v, b = self._resid([buf[t - 1]], qo[None])
            return v[0], b[0], qo.astype(np.int8)
        return self.val[qo + 128], self.out2in[qo + 128], qo.astype(np.int8)

    def forecast(self, ts):
        """Open-loop forecasts on true history: values [B, H]."""
        out = []
        ts = np.asarray(ts)
        for i in range(0, len(ts), 2048):
            qo = self.raw(self.meas, ts[i:i + 2048]).astype(np.int64)
            out.append(self._resid(self.meas[ts[i:i + 2048] - 1], qo)[0] if self.resid else self.val[qo + 128])
        return np.concatenate(out)


class Baseline:
    """Float baseline. Buffer domain = z (float64)."""

    def __init__(self, var, name):
        d = self.d = data(var)
        self.name, self.macs = name, 0
        self.meas = d["z"].astype(np.float64)
        if name == "linear":
            n_tr, n_va = d["split"]
            Xtr, Ytr, _ = cm.windows(d, 0, n_tr)
            Xva, Yva, _ = cm.windows(d, n_tr, n_va)
            A = lambda X: np.hstack([X.reshape(len(X), -1), np.ones((len(X), 1))]).astype(np.float64)
            best = None
            for a in (1e-3, 1e-2, 1e-1, 1, 10, 100):
                R = a * np.eye(A(Xtr).shape[1])
                R[-1, -1] = 0
                W = np.linalg.solve(A(Xtr).T @ A(Xtr) + R, A(Xtr).T @ Ytr)
                mse = float(((A(Xva) @ W - Yva) ** 2).mean())
                best = min(best or (mse, a, W), (mse, a, W), key=lambda r: r[0])
            self.alpha, self.W = best[1], best[2]
            self.macs = self.W.size

    def new_buffer(self):
        return self.meas.copy()

    def zplan(self, buf, ts):
        d = self.d
        ts = np.asarray(ts)
        if self.name == "persistence":
            return np.repeat(np.stack([buf[t - 1] for t in ts])[:, None], H, 1)
        if self.name == "linex":                  # send-on-delta with linear extrapolation of the last 2 h
            last = np.stack([buf[t - 1] for t in ts])
            slope = last - np.stack([buf[t - 2] for t in ts])
            return last[:, None] + slope[:, None] * np.arange(1, H + 1)
        if self.name == "seasonal24":
            return np.stack([buf[t - 24:t] for t in ts])
        if self.name == "climatology":
            c = d["clim"]                         # plan entries past the end of the series are never used
            return c[np.minimum(ts[:, None] + np.arange(H), len(c) - 1)]
        F = d["F"]
        X = np.stack([np.column_stack([buf[t - L:t], F[t - L:t, 1:]]).reshape(-1) for t in ts])
        return np.hstack([X, np.ones((len(ts), 1))]) @ self.W

    def plan(self, buf, t):
        z = self.zplan(buf, [t])[0]
        return self.d["lo"] + self.d["scale"] * z, z, None

    def forecast(self, ts):
        return self.d["lo"] + self.d["scale"] * self.zplan(self.meas, ts)


class NLMS:
    """NLMS adaptive filter, the classic DPS predictor (Santini & Roemer 2006). Buffer domain = z (float64).

    Input = the last p buffer values + bias. Both sides learn deterministically from the shared buffer: before
    each plan the weights are updated over the hours since the previous plan (one-step NLMS update
    w += mu * e * x / (delta + |x|^2)); the plan is the recursive H-step forecast with the current weights.
    Silent hours hold the plan values, which the same weights predict exactly (e = 0), so in effect only
    transmitted measurements (and re-based hours) teach the filter, as in the original scheme. The filter
    starts from w = 0 at hour p and learns online over the true history up to the start of the evaluated
    period. Order p and step size mu are chosen on val (open-loop 24 h MAE), like alpha of the AR-X."""

    P_GRID, MU_GRID, DELTA = (2, 4, 8, 24), (0.005, 0.02, 0.1, 0.5), 1e-6

    def __init__(self, var, p=None, mu=None):
        d = self.d = data(var)
        self.name = "nlms"
        self.meas = d["z"].astype(np.float64)
        if p is None and var in _NLMS_HP:
            p, mu = _NLMS_HP[var]
        if p is None:
            n_tr, n_va = d["split"]
            _, _, ts = cm.windows(d, n_tr, n_va)
            yv = self.meas[ts[:, None] + np.arange(H)]
            best = None
            for pp in self.P_GRID:
                for m in self.MU_GRID:
                    self.p, self.mu = pp, m
                    mae = float(np.nan_to_num(np.abs(self.zforecast(ts) - yv).mean(), nan=np.inf))
                    if best is None or mae < best[0]:
                        best = (mae, pp, m)
            p, mu = _NLMS_HP[var] = best[1], best[2]
        self.p, self.mu = p, mu
        self.macs = (p + 1) * (H + 1)            # one update + H recursive steps per plan (order of magnitude)
        self._warm = {}

    def _learn(self, s, w, t0, t1, keep=None):
        """NLMS updates on s for hours t0 .. t1-1 (in place on w). keep: dict t -> copy of w before hour t."""
        p, mu, dl = self.p, self.mu, self.DELTA
        for t in range(max(t0, p), t1):
            if keep is not None and t in keep:
                keep[t] = w.copy()
            x = np.append(s[t - p:t], 1.0)
            e = s[t] - x @ w
            w += (mu * e / (dl + x @ x)) * x
            if not np.isfinite(w).all():
                w[:] = 0.0                        # diverged (large mu): restart, deterministic on both sides
        return w

    def _rollout(self, hist, W):
        """Recursive H-step forecasts. hist [B, p], W [B, p+1] -> [B, H]."""
        hist = hist.copy()
        out = np.empty((len(hist), H))
        with np.errstate(all="ignore"):
            for k in range(H):
                out[:, k] = (hist * W[:, :-1]).sum(1) + W[:, -1]
                hist = np.concatenate([hist[:, 1:], out[:, k:k + 1]], 1)
        return out

    def zforecast(self, ts):
        ts = np.asarray(ts)
        keep = dict.fromkeys(ts.tolist())
        w = self._learn(self.meas, np.zeros(self.p + 1), 0, int(ts.max()) + 1, keep)
        W = np.stack([keep[t] for t in ts.tolist()])
        hist = np.stack([self.meas[t - self.p:t] for t in ts])
        return self._rollout(hist, W)

    def forecast(self, ts):
        return self.d["lo"] + self.d["scale"] * self.zforecast(ts)

    def new_buffer(self):
        self._w, self._t = None, None
        return self.meas.copy()

    def plan(self, buf, t):
        if self._w is None:                       # first plan of a run: buffer before t == true history
            if t not in self._warm:
                self._warm[t] = self._learn(self.meas, np.zeros(self.p + 1), 0, t)
            self._w, self._t = self._warm[t].copy(), t
        self._learn(buf, self._w, self._t, t)
        self._t = t
        z = self._rollout(buf[None, t - self.p:t], self._w[None])[0]
        return self.d["lo"] + self.d["scale"] * z, z, None


def make(var, name, seed=None):
    if name in NN:
        return Int8Net(var, name, seed)
    return NLMS(var) if name == "nlms" else Baseline(var, name)


# ------------------------------------------------------------------ DPS
def rebase(buf, last, t, delta):
    """Re-basing after a transmission at hour t (mode "rebase").

    The silent hours since the last real value (last+1 .. t-1) hold plan values, and the transmitted
    measurement differs from the plan by delta (> eps). Without re-basing the model input then contains a
    jump of at least eps in one hour, which slow variables never show (pressure: eps = 5.5 hPa at 10 %,
    real hourly changes < 1 hPa); the LSTM extrapolates it as a steep trend and the next plan fails. Both
    sides know delta, so both add a linear ramp 0 -> delta over the silent hours in the input window: no
    extra bytes, the history becomes continuous. Only the model input changes; the values the server has
    already reported for the silent hours stay as they were (within eps), so the guarantee is unchanged.
    int8 buffers use integer arithmetic only (round half away from zero) so the ESP32 can match bit for bit."""
    den = t - last
    for j in range(max(last + 1, t - L), t):
        num = (j - last) * delta
        if buf.dtype == np.int8:
            r = (2 * abs(num) + den) // (2 * den)
            buf[j] = min(127, max(-128, int(buf[j]) + (r if num >= 0 else -r)))
        else:
            buf[j] += num / den


def dps(f, t_from, t_to, eps, mode):
    """Single-variable DPS over [t_from, t_to). mode: hourly | anchored | rebase (anchored + re-basing).
    -> dict(tx mask, n_inf, recon err, trace crc)."""
    d = f.d
    y, thr = d["y"], float(eps) * float(d["scale"])
    buf = f.new_buffer()
    n = t_to - t_from
    tx = np.zeros(n, bool)
    err = np.zeros(n)
    n_inf, P, k = 0, None, 0
    crc = 0
    last = t_from - 1                                 # last hour whose buffer value is a real measurement
    for i, t in enumerate(range(t_from, t_to)):
        if mode == "hourly" or P is None or k == H:
            P, k = f.plan(buf, t), 0
            n_inf += 1
            if P[2] is not None:
                crc = zlib.crc32((P[2][:1] if mode == "hourly" else P[2]).tobytes(), crc)
        e = abs(float(y[t]) - float(P[0][k]))
        if e <= thr:
            buf[t] = P[1][k]
            err[i] = e
            k += 1
        else:
            tx[i] = True
            if mode == "rebase" and t - 1 > last:
                rebase(buf, last, t, int(f.meas[t]) - int(P[1][k]) if buf.dtype == np.int8
                       else float(f.meas[t]) - float(P[1][k]))
            buf[t] = f.meas[t]
            last = t
            P = None
    return {"tx": tx, "n_inf": n_inf, "mae": float(err.mean()), "max_err": float(err.max()), "crc": crc}


def node_dps(fs, t_from, t_to, eps, mode):
    """Several variables on one node. mode: hourly | independent | piggyback, the last two optionally with
    re-basing after a transmission ("independent+rb", "piggyback+rb", see rebase()).
    -> per-hour number of values in the packet [n] and inferences per hour [n]."""
    n = t_to - t_from
    rb = mode.endswith("+rb")
    mode = mode.removesuffix("+rb")
    bufs = [f.new_buffer() for f in fs]
    thr = [float(eps) * float(f.d["scale"]) for f in fs]
    P, k = [None] * len(fs), [0] * len(fs)
    last = [t_from - 1] * len(fs)
    vals, infs = np.zeros(n, int), np.zeros(n, int)
    for i, t in enumerate(range(t_from, t_to)):
        out = []
        for j, f in enumerate(fs):
            if mode == "hourly" or P[j] is None or k[j] == H:
                P[j], k[j] = f.plan(bufs[j], t), 0
                infs[i] += f.macs > 0
            out.append(abs(float(f.d["y"][t]) - float(P[j][0][k[j]])) > thr[j])
        send_all = mode == "piggyback" and any(out)
        for j, f in enumerate(fs):
            if out[j] or send_all:
                b = bufs[j]
                if rb and t - 1 > last[j]:
                    rebase(b, last[j], t, int(f.meas[t]) - int(P[j][1][k[j]]) if b.dtype == np.int8
                           else float(f.meas[t]) - float(P[j][1][k[j]]))
                b[t] = f.meas[t]
                last[j] = t
                P[j] = None
                vals[i] += 1
            else:
                bufs[j][t] = P[j][1][k[j]]
                k[j] += 1
    return vals, infs


# ------------------------------------------------------------------ statistics
def block_bootstrap(diff, block=168, reps=2000, seed=0):
    """Moving-block bootstrap of mean(diff) (autocorrelated hourly series). -> (mean, lo95, hi95, p two-sided)."""
    diff = np.asarray(diff, np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    m = diff[idx].mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, p))


# ------------------------------------------------------------------ per variable job
def run_var(args):
    var, seeds, do_hourly_all = args
    t0 = time.time()
    d = data(var)
    col = VARS[var]
    n_tr, n_va = d["split"]
    n = len(d["y"])
    splits = {"val": (n_tr, n_va), "test": (n_va, n)}
    dep = {m: deployed_seed(col, m) for m in NN}
    res = {"var": var, "col": col, "unit": d["unit"], "scale": float(d["scale"]), "deployed_seed": dep,
           "forecast": {}, "dps": {}, "macs": {}}

    # ---- forecasting accuracy (open loop, true history): MAE per horizon
    fc = {}
    for split, (a, b) in splits.items():
        _, Y, ts = cm.windows(d, a, b)
        ytrue = d["y"][ts[:, None] + np.arange(H)].astype(np.float64)
        res["forecast"][split] = {"n_windows": int(len(ts))}
        for name in BASE + NN:
            for s in (seeds if name in NN else [None]):
                f = make(var, name, s)
                res["macs"][name] = f.macs
                err = np.abs(f.forecast(ts) - ytrue)                     # [B, H]
                key = name if s is None else f"{name}/{s}"
                res["forecast"][split][key] = {"mae_h": err.mean(0).tolist(), "mae": float(err.mean()),
                                               "rmse": float(np.sqrt((err ** 2).mean()))}
                if split == "test":
                    fc[key] = err.mean(1)                               # per-window MAE over 24 h
    # best baseline / best seed chosen on VAL
    V = res["forecast"]["val"]
    best_base = min(BASE, key=lambda b: V[b]["mae"])
    res["best_baseline_forecast"] = best_base
    stats = {}
    for m in NN:
        dm = np.mean([fc[f"{m}/{s}"] for s in seeds], 0)                # seed-averaged per-window MAE
        stats[f"{m}_vs_{best_base}"] = block_bootstrap(dm - fc[best_base])
    stats["lstm_vs_mlp"] = block_bootstrap(np.mean([fc[f"lstm/{s}"] for s in seeds], 0) -
                                           np.mean([fc[f"mlp/{s}"] for s in seeds], 0))
    res["forecast_stats"] = stats

    # ---- single-variable DPS: hourly vs anchored, all eps
    masks = {}
    for split, (a, b) in splits.items():
        R = res["dps"][split] = {}
        for name in BASE + NN:
            for s in (seeds if name in NN else [None]):
                hourly = do_hourly_all or s is None or s == dep.get(name)
                f = make(var, name, s)
                key = name if s is None else f"{name}/{s}"
                for e in EPS:
                    for mode in (("hourly", "anchored", "rebase") if hourly else ("anchored", "rebase")):
                        r = dps(f, a, b, e, mode)
                        R.setdefault(key, {}).setdefault(str(e), {})[mode] = {
                            "tx": float(r["tx"].mean()), "n_tx": int(r["tx"].sum()), "n_inf": r["n_inf"],
                            "hours": b - a, "mae": r["mae"], "max_err": r["max_err"], "eps_abs": e * float(d["scale"]),
                            "violations": int(r["max_err"] > e * float(d["scale"]) + 1e-12), "crc": r["crc"]}
                        if split == "test":
                            masks[(key, str(e), mode)] = r["tx"]
    # paired block bootstrap on per-hour tx indicators (deployed seeds) vs best baseline on VAL; hourly and
    # anchored networks vs the best anchored baseline, rebase networks vs the best baseline with re-basing
    T = res["dps"]["val"]
    dstats = {}
    for e in map(str, EPS):
        bb = min(BASE, key=lambda b: T[b][e]["anchored"]["tx"])
        bbr = min(BASE, key=lambda b: T[b][e]["rebase"]["tx"])
        dstats[e] = {"best_baseline": bb, "best_baseline_rebase": bbr}
        for m in NN:
            for mode in ("hourly", "anchored", "rebase"):
                k = (f"{m}/{dep[m]}", e, mode)
                ref = (bbr, e, "rebase") if mode == "rebase" else (bb, e, "anchored")
                if k in masks:
                    dstats[e][f"{m}_{mode}"] = block_bootstrap(masks[k].astype(float) - masks[ref].astype(float))
    res["dps_stats"] = dstats
    res["seconds"] = time.time() - t0
    print(f"[{var}] done in {res['seconds']:.0f} s", flush=True)
    return res


def run_node(names_by_var, label, seeds_by_var, split="test"):
    """Node scenario (deployed seeds). -> {eps: {model: {mode: {...}}}}."""
    vs = list(names_by_var)
    d0 = data(vs[0])
    n_tr, n_va = d0["split"]
    a, b = (n_va, len(d0["y"])) if split == "test" else (n_tr, n_va)
    out = {}
    for e in EPS:
        out[str(e)] = {}
        for model in ("persistence", "linex", "nlms", "linear") + NN:
            fs = [make(v, model, seeds_by_var[v][model] if model in NN else None) for v in vs]
            out[str(e)][model] = {}
            for mode in ("hourly", "independent", "piggyback", "independent+rb", "piggyback+rb"):
                if model == "persistence" and (mode == "hourly" or mode.endswith("+rb")):
                    continue                      # identical to anchored persistence (plan = last real value)
                vals, infs = node_dps(fs, a, b, e, mode)
                hist = np.bincount(vals, minlength=len(vs) + 1)
                out[str(e)][model][mode] = {"hours": b - a, "packets": float((vals > 0).mean()),
                                            "values": float(vals.sum() / (b - a)), "inf_per_h": float(infs.mean()),
                                            "packet_hist": hist.tolist()}
        print(f"[node {label}] eps {e} done", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    avail = [v for v in VARS if VARS[v] in cm.TARGETS]     # Jena has no GHI
    ap.add_argument("--vars", nargs="+", default=avail, choices=avail)
    ap.add_argument("--quick", action="store_true", help="deployed seeds only, no hourly runs for other seeds")
    ap.add_argument("--hourly-all", action="store_true", help="hourly DPS for every seed (slow: ~20 s per run)")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    seeds = list(SEEDS)
    jobs = [(v, seeds, args.hourly_all) for v in args.vars]
    with Pool(min(args.jobs, len(jobs))) as p:
        per_var = {r["var"]: r for r in p.map(run_var, jobs)}

    dep = {v: per_var[v]["deployed_seed"] for v in args.vars}
    res = {"per_var": per_var, "eps": list(EPS), "L": L, "H": H, "seeds": seeds}
    # node3 / node4w exist in every dataset (same variables -> datasets comparable); node4 = reference node with
    # BH1750 (energy model), node5 = all five variables (SOLETE, NREL). Names follow the content, not the count.
    node_sets = {}
    for lbl, vs in (("node3", ["temp", "hum", "pres"]), ("node4w", ["temp", "hum", "pres", "wind"]),
                    ("node4", list(NODE4)), ("node5", ["temp", "hum", "pres", "wind", "ghi"])):
        if all(v in args.vars for v in vs):
            node_sets[lbl] = vs
    node_jobs = [(lbl, vs) for lbl, vs in node_sets.items()]
    outs = []
    if node_jobs:          # at most --jobs workers: 16 GB RAM is not enough for 4 node workers + other runs
        with Pool(min(args.jobs, len(node_jobs))) as p:
            outs = p.starmap(run_node, [({v: None for v in vs}, lbl, {v: dep[v] for v in vs}) for lbl, vs in node_jobs])
    res["node"] = {lbl: o for (lbl, _), o in zip(node_jobs, outs)}
    res["node_vars"] = node_sets
    p = cm.OUT / "long_horizon.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"-> {p}")
    report(res)


# ------------------------------------------------------------------ report
def report(res):
    pv = res["per_var"]
    print("\n=== Forecasting, TEST, MAE over 24 h (int8 networks: mean+-std over seeds; best baseline chosen on VAL) ===")
    print(f"{'var':<6}{'unit':<8}" + "".join(f"{b:>13}" for b in BASE) + f"{'MLP':>16}{'LSTM':>16}   best on VAL")
    for v, r in pv.items():
        T, V = r["forecast"]["test"], r["forecast"]["val"]
        nn = {m: [T[f"{m}/{s}"]["mae"] for s in res["seeds"]] for m in NN}
        cand = {b: V[b]["mae"] for b in BASE} | {m: np.mean([V[f"{m}/{s}"]["mae"] for s in res["seeds"]]) for m in NN}
        print(f"{v:<6}{r['unit']:<8}" + "".join(f"{T[b]['mae']:>13.3f}" for b in BASE) +
              "".join(f"{np.mean(nn[m]):>10.3f}+-{np.std(nn[m]):.3f}" for m in ("mlp", "lstm")) +
              f"   {min(cand, key=cand.get)}")
    print("\nblock bootstrap (168 h blocks) of per-window MAE difference, TEST: mean [95% CI] p")
    for v, r in pv.items():
        for k, (m, lo, hi, p) in r["forecast_stats"].items():
            print(f"  {v:<6}{k:<26}{m:+.4f} [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}")

    print("\n=== Forecast MAE by horizon (TEST, deployed seeds) h = 1, 6, 12, 24 ===")
    for v, r in pv.items():
        T = r["forecast"]["test"]
        for name in BASE + tuple(f"{m}/{r['deployed_seed'][m]}" for m in NN):
            h = T[name]["mae_h"]
            print(f"  {v:<6}{name:<14}" + "".join(f"{h[i]:>9.3f}" for i in (0, 5, 11, 23)))

    print("\n=== DPS per variable, TEST, deployed seeds: tx % / inferences per day ===")
    for e in map(str, res["eps"]):
        print(f"\neps = {float(e):.0%}")
        print(f"{'var':<6}" + "".join(f"{n:>13}" for n in BASE) + "".join(
            f"{m.upper() + ' ' + mode:>18}" for m in NN for mode in ("hourly", "anch.", "rebase")))
        for v, r in pv.items():
            D = r["dps"]["test"]
            cells = "".join(f"{100 * D[b][e]['anchored']['tx']:>13.1f}" for b in BASE)
            for m in NN:
                for mode in ("hourly", "anchored", "rebase"):
                    x = D[f"{m}/{r['deployed_seed'][m]}"][e][mode]
                    cells += f"{100 * x['tx']:>9.1f} {24 * x['n_inf'] / x['hours']:>5.1f}/d "
            print(f"{v:<6}{cells}")

    for mode in ("anchored", "rebase"):
        print(f"\n=== DPS {mode}, TEST, mean+-std over 5 seeds (tx %) ===")
        for v, r in pv.items():
            D = r["dps"]["test"]
            s = ""
            for m in NN:
                for e in map(str, res["eps"]):
                    a = [100 * D[f"{m}/{k}"][e][mode]["tx"] for k in res["seeds"]]
                    s += f"  {m} {float(e):.0%}: {np.mean(a):5.1f}+-{np.std(a):.1f}"
            print(f"{v:<6}{s}")

    for lbl, by_e in res["node"].items():
        print(f"\n=== Node {lbl} ({', '.join(res['node_vars'][lbl])}), TEST, deployed seeds ===")
        print(f"{'eps':<6}{'model':<13}{'mode':<13}{'packets %':>10}{'values/h':>10}{'inf/h':>8}")
        for e, by_m in by_e.items():
            for m, by_mode in by_m.items():
                for mode, x in by_mode.items():
                    print(f"{float(e):<6.0%}{m:<13}{mode:<13}{100 * x['packets']:>10.1f}{x['values']:>10.2f}"
                          f"{x['inf_per_h']:>8.2f}")


if __name__ == "__main__":
    main()
