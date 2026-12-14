"""Additional evaluations for the major revision of the book chapter (no training, no new hardware measurement).

Everything here re-uses the trained int8 models, the bit-exact TFLM port and the times already measured on the
ESP32-S3; it only re-runs the DPS simulation and aggregates stored results.

  sv      single-variable DPS (anchored + re-basing) for one dataset / step (DPS_DATASET, DPS_STEP):
          send-on-delta, seasonal naive (hourly step only), MLP, LSTM, CNN-LSTM (5 seeds), eps 2 / 5 / 10 %;
          messages, inferences, 24 h blocks without any message (one heartbeat / sync message each, for every
          event-driven scheme incl. send-on-delta), per-sample DPS of the deployed seeds, and a moving-block
          bootstrap (daily blocks) of the message difference best network - send-on-delta
          -> out/review/sv_<dataset>_<step>.json
  node    SOLETE four-sensor node (temperature, humidity, pressure, GHI), all eps: send-on-delta, seasonal naive,
          MLP, LSTM, CNN-LSTM (deployed seeds), independent / piggyback, heartbeat blocks, energy for the
          measured message time over the hotspot (1.79 s) and with fast reconnect (0.23 s), plus daily batching
          -> out/review/node_solete.json
  static  float32 vs int8 (results.json of every seed), interpolated share of the test part, int8 saturation
          -> out/review/static.json
  report  -> out/review/review.md

  $env:DPS_DATASET="jena"; .venv\\Scripts\\python review_extra.py sv
  .venv\\Scripts\\python review_extra.py node
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import compare_models as cm
import dps_energy as de
import energy_model as em
import long_horizon as lh
from dps_live import VARS

OUT = Path(__file__).with_name("out") / "review"
SEEDS = (0, 1, 2) if cm.DATASET == "nrel" else (0, 1, 2, 3, 4)   # NREL: three trained seeds
NN = ("mlp", "lstm", "cnn_lstm")
EPS = cm.EPS_LIST
DATASETS = ("solete", "jena", "nrel")
STEPS = ("1h", "20min", "10min")


def base_names():
    """Seasonal naive y(t+k-24h) needs the value 24 h back inside the 24-sample window: hourly step only."""
    return ("persistence", "seasonal24") if cm.STEP == "1h" else ("persistence",)


def blocks_without(mask, block):
    """Number of consecutive blocks of `block` samples (from the start of the test part) with no message."""
    n = len(mask) // block * block
    full = (~mask[:n].reshape(-1, block).any(1)).sum()
    rest = len(mask) - n
    return int(full + (rest > 0 and not mask[n:].any()))


def with_heartbeat(mask, block):
    """Message mask plus one heartbeat at the last sample of every block without a message (as blocks_without)."""
    m = mask.astype(float).copy()
    for s in range(0, len(m), block):
        if not mask[s:s + block].any():
            m[min(s + block, len(m)) - 1] = 1.0
    return m


def boot_blocks(diff, block, reps=2000, seed=0):
    """Moving-block bootstrap of the mean of a per-sample difference -> (mean, lo95, hi95)."""
    diff = np.asarray(diff, np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------ single variable
def sv_job(args):
    var, name, seed = args
    d = lh.data(var)
    n_tr, n_va = d["split"]
    a, b = n_va, len(d["y"])
    f = de.make(var, name, seed)
    day = 24 * cm.STEPS_PER_H
    out = {}
    for e in EPS:
        r = lh.dps(f, a, b, e, "rebase")
        out[str(e)] = {"n_tx": int(r["tx"].sum()), "n_inf": int(r["n_inf"]), "empty_days": blocks_without(r["tx"], day),
                       "max_err": r["max_err"], "ok": bool(r["max_err"] <= e * d["scale"] + 1e-9),
                       "mask": np.packbits(r["tx"]).tobytes().hex()}
    return var, name, seed, out, b - a


def sv_hourly_job(args):
    """Per-sample (hourly) DPS of a deployed seed, for the comparison with the anchored scheme."""
    var, name, seed = args
    d = lh.data(var)
    n_tr, n_va = d["split"]
    a, b = n_va, len(d["y"])
    f = de.make(var, name, seed)
    return var, name, seed, {str(e): {m: (lambda r: {"n_tx": int(r["tx"].sum()), "n_inf": int(r["n_inf"])})(
        lh.dps(f, a, b, e, m)) for m in ("hourly", "rebase")} for e in EPS}


def run_sv(jobs):
    avail = [v for v in VARS if VARS[v] in cm.TARGETS and (cm.STEP == "1h" or v in de.COMMON)]
    tasks = [(v, n, None) for v in avail for n in base_names()] + [(v, m, s) for v in avail for m in NN for s in SEEDS]
    with Pool(jobs) as p:
        res = p.map(sv_job, tasks, chunksize=1)
    R = {"dataset": cm.DATASET, "step": cm.STEP, "samples_per_h": cm.STEPS_PER_H, "per_var": {}}
    for var, name, seed, out, n in res:
        V = R["per_var"].setdefault(var, {"n": n, "models": {}})
        V["models"].setdefault(name, {})[str(seed)] = out
    if cm.STEP == "1h" and cm.DATASET == "solete":     # per-sample vs anchored (deployed seeds), as on the chip
        dep = [(v, m, lh.deployed_seed(VARS[v], m)) for v in avail for m in NN]
        with Pool(jobs) as p:
            for var, name, seed, out in p.map(sv_hourly_job, dep, chunksize=1):
                R["per_var"][var].setdefault("hourly_vs_anchored", {})[name] = {"seed": seed, **out}
    summarise_sv(R)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"sv_{cm.DATASET}_{cm.STEP}.json"
    p.write_text(json.dumps(R, indent=1))
    print(f"-> {p}")


def summarise_sv(R):
    """Adds means / std over seeds, heartbeat-corrected ratios and the bootstrap of best network vs SoD."""
    day = 24 * R["samples_per_h"]
    for var, V in R["per_var"].items():
        n = V["n"]
        S = V["summary"] = {}
        masks = {}
        for name, by_seed in V["models"].items():
            for e in map(str, EPS):
                tx = np.array([x[e]["n_tx"] for x in by_seed.values()]) / n
                hb = np.array([x[e]["n_tx"] + x[e]["empty_days"] for x in by_seed.values()]) / n
                inf = np.array([x[e]["n_inf"] for x in by_seed.values()]) / n
                S.setdefault(name, {})[e] = {"tx": float(tx.mean()), "tx_std": float(tx.std()),
                                             "tx_hb": float(hb.mean()), "tx_hb_std": float(hb.std()),
                                             "inf": float(inf.mean()),
                                             "all_ok": all(x[e]["ok"] for x in by_seed.values())}
                masks[(name, e)] = np.mean([with_heartbeat(np.unpackbits(np.frombuffer(bytes.fromhex(x[e]["mask"]),
                                                                                       np.uint8))[:n].astype(bool), day)
                                            for x in by_seed.values()], 0)
        B = V["bootstrap"] = {}
        for e in map(str, EPS):
            best = min(NN, key=lambda m: S[m][e]["tx"])
            B[e] = {"best_network": best,
                    "best_minus_sod": boot_blocks(masks[(best, e)] - masks[("persistence", e)], day)}
            if ("seasonal24", e) in masks:
                B[e]["seasonal_minus_sod"] = boot_blocks(masks[("seasonal24", e)] - masks[("persistence", e)], day)
                B[e]["best_minus_seasonal"] = boot_blocks(masks[(best, e)] - masks[("seasonal24", e)], day)


# ------------------------------------------------------------------ node
def node_job(args):
    name, mode, seeds, e = args
    vs = list(lh.NODE4)
    d0 = lh.data(vs[0])
    n_tr, n_va = d0["split"]
    a, b = n_va, len(d0["y"])
    fs = [de.make(v, name, seeds.get(v)) for v in vs]
    vals, infs = lh.node_dps(fs, a, b, e, mode)
    pk = vals > 0
    return name, mode, str(e), {"hours": b - a, "packets": int(pk.sum()), "values": int(vals.sum()),
                                "inf": int(infs.sum()), "empty_days": blocks_without(pk, 24)}


def node_energy_inputs():
    """Event energies of the reference node [J] from the on-chip times (same model as Table 'events')."""
    B = de.bench_records()                      # esp32_bench_cnn.json (latency, init of all three models)
    lat, init = {}, {}
    for r in B:
        if r.get("type") == "latency":
            lat.setdefault(r["kind"], []).append(r["mean_us"] * 1e-6)
        if r.get("type") == "model":
            init.setdefault(r["kind"], []).append(r["init_us_mean"] * 1e-6)
    e_event = {k: em.V * em.I_CPU_INF * (np.mean(lat[k]) + np.mean(init[k])) for k in lat}
    M = em.measured(em.bench())                 # esp32_bench.json: wake-up, Wi-Fi message over the hotspot
    W = next(r for r in de.bench_records() if r.get("type") == "wake")    # default vs fast reconnect, same network
    pub = [x * 1e-6 for x in W["mqtt_puback_us"] if x > 0]
    fast = [x for x, f in zip([x * 1e-6 for x in W["mqtt_puback_us"]], W["wifi_fast"]) if f and x > 0]
    dflt = [x for x, f in zip([x * 1e-6 for x in W["mqtt_puback_us"]], W["wifi_fast"]) if not f and x > 0]
    t_msg = {"hotspot": M["wifi_msg"], "lan_default": float(np.median(dflt)), "lan_fast": float(np.median(fast))}
    E_msg = {k: em.e_wifi(t) for k, t in t_msg.items()}
    E_floor = em.V * 3600 * (em.I_DEEP + sum(s["i_idle"] for s in em.SENS.values()))
    E_wake = em.V * em.ASSUME_NODE["boot_current"] * M["boot"]
    return {"e_event": e_event, "t_msg": t_msg, "E_msg": E_msg, "E_floor_h": E_floor, "E_wake": E_wake,
            "boot_s": M["boot"], "E_sense": em.e_sense(), "p_wifi_W": em.e_wifi(1.0), "unused_pub": pub}


def run_node(jobs):
    vs = list(lh.NODE4)
    seeds = {m: {v: lh.deployed_seed(VARS[v], m) for v in vs} for m in NN}
    tasks = []
    for e in EPS:
        tasks += [("persistence", m, {}, e) for m in ("independent", "piggyback")]
        tasks += [("seasonal24", m, {}, e) for m in ("independent", "piggyback")]
        tasks += [(m, mode, seeds[m], e) for m in NN for mode in ("independent", "piggyback")]
        tasks += [("lstm", "hourly", seeds["lstm"], e)]
    with Pool(jobs) as p:
        res = p.map(node_job, tasks, chunksize=1)
    R = {"vars": vs, "seeds": seeds, "rows": {}, "energy_inputs": node_energy_inputs()}
    for name, mode, e, x in res:
        R["rows"].setdefault(e, {})[f"{name} {mode}"] = x
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "node_solete.json"
    p.write_text(json.dumps(R, indent=1))
    print(f"-> {p}")


def node_energy(R, heartbeat):
    """mJ per hour of every node row for every message cost. heartbeat: add one message per 24 h without any."""
    I = R["energy_inputs"]
    fixed = I["E_floor_h"] + I["E_wake"] + I["E_sense"]
    out = {}
    for e, rows in R["rows"].items():
        out[e] = {}
        allrows = {"periodic": {"hours": 1, "packets": 1, "inf": 0, "empty_days": 0},
                   "batching": {"hours": 24, "packets": 1, "inf": 0, "empty_days": 0}} | rows
        for k, x in allrows.items():
            kind = k.split()[0]
            n = x["hours"]
            msg = (x["packets"] + (x["empty_days"] if heartbeat else 0)) / n
            inf = x["inf"] / n
            e_inf = I["e_event"].get(kind, 0.0)
            out[e][k] = {"msg": msg, "inf_h": inf,
                         "mJ_h": {c: 1e3 * (fixed + inf * e_inf + msg * I["E_msg"][c]) for c in I["E_msg"]}}
    return out


# ------------------------------------------------------------------ static aggregations
def run_static():
    S = {"f32_vs_i8": {}, "interp": {}, "saturation": {}}
    import importlib
    for ds in DATASETS:
        import os
        os.environ["DPS_DATASET"] = ds
        os.environ["DPS_STEP"] = "1h"
        importlib.reload(cm)
        cm.set_clock(True)
        for col in cm.TARGETS:
            acc = {}
            for s in SEEDS:
                p = cm.out_dir(col, s) / "results.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                for m in NN:
                    if m in r and "f32" in r[m] and "i8" in r[m]:
                        for kind in ("f32", "i8"):
                            T = r[m][kind]["test"]
                            acc.setdefault(m, {}).setdefault(kind, []).append(
                                (T["mae"][0], T["mae"][1], *(T["dps"][str(e)][0] for e in EPS)))
            S["f32_vs_i8"].setdefault(ds, {})[col] = {
                m: {k: np.mean(v, 0).tolist() for k, v in by.items()} | {"n_seeds": len(by["i8"])}
                for m, by in acc.items()}
            # interpolated share of the test part (hourly grid), longest interpolated run
            path = cm.data_path(col)
            s_raw = raw_series(path, col)
            n = len(s_raw)
            n_tr, n_va = int(0.70 * n), int(0.15 * n)
            test = s_raw.iloc[n_tr + n_va:].isna().to_numpy()
            runs = np.diff(np.flatnonzero(np.diff(np.r_[0, test.astype(int), 0])))[::2] if test.any() else [0]
            allm = s_raw.isna().to_numpy()
            runs_all = np.diff(np.flatnonzero(np.diff(np.r_[0, allm.astype(int), 0])))[::2] if allm.any() else [0]
            S["interp"].setdefault(ds, {})[col] = {"test_share": float(test.mean()), "test_longest": int(max(runs)),
                                                   "all_share": float(allm.mean()), "all_longest": int(max(runs_all))}
            # int8 saturation of the measured test values in the model input (LSTM, seed 0)
            d = cm.prepare(str(path), col)
            z = d["z"][d["split"][1]:]
            S["saturation"].setdefault(ds, {})[col] = {"below": float((z < 0).mean()), "above": float((z > 1).mean())}
        print(f"[static] {ds} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "static.json"
    p.write_text(json.dumps(S, indent=1))
    print(f"-> {p}")


def run_seasonal_accuracy():
    """RMSE / R^2 of seasonal naive on the test part (same evaluation as accuracy_metrics.py), one dataset."""
    import accuracy_metrics as am
    avail = [v for v in VARS if VARS[v] in cm.TARGETS]
    res = {}
    for var in avail:
        d = lh.data(var)
        n_tr, n_va = d["split"]
        _, _, ts = cm.windows(d, n_va, len(d["y"]))
        y = d["y"][ts[:, None] + np.arange(lh.H)].astype(np.float64)
        m = am.metrics(lh.make(var, "seasonal24").forecast(ts), y)
        res[var] = {"rmse_all": m["all"]["rmse"], "r2_all": m["all"]["r2"], "mae_all": m["all"]["mae"],
                    "rmse_h": m["rmse_h"], "r2_h": m["r2_h"]}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"seasonal_acc_{cm.DATASET}.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"-> {p}")


def raw_series(path, col):
    """compare_models.load() up to the resampling, without the interpolation: NaN = interpolated later."""
    df = pd.read_hdf(path) if str(path).endswith(".h5") else pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.sort_index()
    df = df[~df.index.duplicated()]
    s = df[col].astype(float)
    if col in cm.MISSING:
        bad = s.isin(cm.MISSING[col])
        s = s.mask(bad | bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False))
    if col in cm.STUCK:
        v, n = cm.STUCK[col]
        eq = s == v
        run = eq.groupby((~eq).cumsum()).transform("sum")
        s = s.mask(eq & (run >= n * cm.STEPS_PER_H))
    lo, hi = cm.VALID.get(col, (-np.inf, np.inf))
    s = s.where((s >= lo) & (s <= hi))
    if col in cm.SPIKE:
        s = s.mask((s - s.rolling(5, center=True, min_periods=3).median()).abs() > cm.SPIKE[col])
    return s.resample(cm.STEP).mean()


# ------------------------------------------------------------------ report
def report():
    md = ["# Review: additional evaluations (no training)", ""]
    for step in STEPS:
        for ds in DATASETS:
            p = OUT / f"sv_{ds}_{step}.json"
            if not p.exists():
                continue
            R = json.loads(p.read_text())
            md += [f"## Single variable, {ds} {step}", "",
                   "| Variable | eps | SoD | SoD+hb | Seasonal | MLP | LSTM | CNN-LSTM | best NN+hb | best-SoD [95% CI] pp |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
            for var, V in R["per_var"].items():
                S = V["summary"]
                for e in map(str, EPS):
                    best = V["bootstrap"][e]["best_network"]
                    m, lo, hi = V["bootstrap"][e]["best_minus_sod"]
                    sea = f"{100 * S['seasonal24'][e]['tx']:.1f}" if "seasonal24" in S else "--"
                    md.append(f"| {var} | {e} | {100 * S['persistence'][e]['tx']:.1f} | {100 * S['persistence'][e]['tx_hb']:.1f} | "
                              f"{sea} | " + " | ".join(f"{100 * S[k][e]['tx']:.1f} ± {100 * S[k][e]['tx_std']:.1f}" for k in NN) +
                              f" | {100 * S[best][e]['tx_hb']:.1f} | {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
            md.append("")
    p = OUT / "node_solete.json"
    if p.exists():
        R = json.loads(p.read_text())
        for hb in (False, True):
            E = node_energy(R, hb)
            md += [f"## Node SOLETE ({'with' if hb else 'without'} heartbeat)", "",
                   "| eps | scheme | msg % | inf/h | mJ/h hotspot | mJ/h LAN fast |", "|---|---|---:|---:|---:|---:|"]
            for e, rows in E.items():
                for k, x in rows.items():
                    md.append(f"| {e} | {k} | {100 * x['msg']:.1f} | {x['inf_h']:.2f} | {x['mJ_h']['hotspot']:.1f} | "
                              f"{x['mJ_h']['lan_fast']:.1f} |")
            md.append("")
        md += ["Energy inputs: " + json.dumps({k: v for k, v in R["energy_inputs"].items() if k != "unused_pub"}), ""]
    (OUT / "review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {OUT / 'review.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("sv", "node", "static", "seasacc", "report"))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cm.set_clock(True)
    {"sv": lambda: run_sv(args.jobs), "node": lambda: run_node(args.jobs), "static": run_static,
     "seasacc": run_seasonal_accuracy,
     "report": report}[args.what]()


if __name__ == "__main__":
    main()


def resummarise(path):
    """Recompute the summary and bootstrap of a stored sv json (masks are stored), e.g. after changing summarise_sv."""
    R = json.loads(Path(path).read_text())
    summarise_sv(R)
    Path(path).write_text(json.dumps(R, indent=1))
