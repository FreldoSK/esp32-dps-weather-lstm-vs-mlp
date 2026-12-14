"""DPS comparison with an energy estimate: persistence, linear AR-X, MLP, LSTM, CNN-LSTM.

For one dataset (DPS_DATASET = solete | jena | nrel) and sampling step (DPS_STEP = 1h | 10min), every variable,
TEST split:
  * forecasting accuracy: open-loop 24-step forecasts on the true history, MAE (all horizons and h = 1);
  * single-variable DPS at eps 2 / 5 / 10 % of the range, anchored plan with re-basing (the proposed scheme, see
    long_horizon.py) and anchored without re-basing for reference: transmitted messages and inferences.
Networks: int8, mean over seeds 0-4, all three through the bit-exact TFLM port (tflm_int8, identical to the
ESP32-S3; CONV_2D / PAD / RESHAPE added for the CNN-LSTM).

Energy per variable and hour (energy_model.py, datasheet currents; sensing and deep sleep are the same in every
scheme and left out), with s = samples per hour (1 or 6):
    periodic (send every sample, no DPS)   E = s * E_tx
    DPS, model m                           E = s * (inf/sample * E_inf(m) + tx/sample * E_tx)
E_inf(m) = 3.3 V * 87.9 mA * t_inf(m); t_inf = int8 LSTM time measured on the ESP32-S3 (11.0 ms) scaled by MACs
(MLP, CNN-LSTM, AR-X). Saving = 1 - E / E_periodic.

  $env:DPS_DATASET="jena"; $env:DPS_STEP="10min"; .venv\\Scripts\\python dps_energy.py   # -> out/jena/dps_energy_10min.json
  .venv\\Scripts\\python dps_energy.py --report                                          # -> out/dps_energy.md
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import compare_models as cm
import energy_model as em
import long_horizon as lh
from dps_live import VARS

OUT = Path(__file__).with_name("out")
SEEDS = (0, 1, 2, 3, 4)
NN = ("mlp", "lstm", "cnn_lstm")
BASE = ("persistence", "linear")
MODELS = BASE + NN
COMMON = ("temp", "hum", "pres", "wind")          # variables all three datasets have; dataset means use these
LABEL = {"periodic": "Periodic (no DPS)", "persistence": "Persistence (send-on-delta)", "linear": "AR-X",
         "mlp": "MLP", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
MODES = ("rebase", "anchored")
RADIOS = ("Wi-Fi", "Wi-Fi fast", "BLE", "LoRa SF7", "LoRa SF12")
DATASETS = {"solete": "SOLETE (Risø, DK)", "jena": "Jena Climate (DE)", "nrel": "NREL SRRL BMS (Golden, US)"}
STEPS = {"1h": "hourly", "20min": "20 min", "10min": "10 min"}


def json_path(ds, step, tag=None):
    """tag: '' = original models, '_resid' = residual output, '_resid_tr7678' etc.; default from the environment."""
    if tag is None:
        tag = ("_resid" if cm.RESID else "") + (f"_tr{cm.TRAIN_HOURS}" if cm.TRAIN_HOURS else "")
    return OUT / ("" if ds == "solete" else ds) / (f"dps_energy{tag}.json" if step == "1h" else f"dps_energy{tag}_{step}.json")


lh.MODEL_FILE.setdefault("cnn_lstm", "cnn_lstm_native_integer_quant.tflite")


def make(var, name, seed):
    return lh.Int8Net(var, name, seed) if name == "cnn_lstm" else lh.make(var, name, seed)


BENCH = OUT / "esp32_bench_cnn.json"          # on-device benchmark incl. CNN-LSTM (bench_capture.py), phase 1
BENCH_WAKE = OUT / "esp32_bench_wake.json"    # phase 2 (deep sleep / Wi-Fi cycles), CONFIG_DPS_BENCH_SKIP_REPLAY


def bench_records():
    return [r for p in (BENCH, BENCH_WAKE) if p.exists() for r in json.loads(p.read_text())]


def wifi_times():
    """Measured time [s] from wake-up to MQTT PUBACK for one message: (default DHCP connect, fast reconnect) or None.
    Wi-Fi cycles of the bench: first half default, second half fast (CONFIG_DPS_BENCH_WIFI_FAST)."""
    w = next((r for r in bench_records() if r.get("type") == "wake"), None)
    if w is None or not w.get("wifi"):
        return None
    t = [x * 1e-6 for x in w["mqtt_puback_us"] if x > 0]
    h = len(t) // 2
    return (float(np.mean(t[:h])), float(np.mean(t[h:]))) if h else (float(np.mean(t)), float(np.mean(t)))


def e_tx():
    """Energy of one message [J] per radio: Wi-Fi from the measured connect + PUBACK time (energy_model.e_wifi),
    BLE / LoRa from datasheet values; without bench data the energy_model assumptions."""
    r = em.radios(em.PAYLOAD_VAR)
    out = {k: r[k][0] for k in ("BLE", "LoRa SF7", "LoRa SF12")}
    wt = wifi_times()
    out["Wi-Fi"] = em.e_wifi(wt[0]) if wt else r["Wi-Fi"][0]
    out["Wi-Fi fast"] = em.e_wifi(wt[1]) if wt else r["Wi-Fi"][1]
    return out


def measured_latency():
    """{kind: mean int8 inference time [s]} measured on the ESP32-S3 (mean over variables), or {}."""
    if not BENCH.exists():
        return {}
    L = {}
    for r in bench_records():
        if r.get("type") == "latency":
            L.setdefault(r["kind"], []).append(r["mean_us"] * 1e-6)
    return {k: float(np.mean(v)) for k, v in L.items()}


def t_inf(name, macs):
    """Inference time [s] on the ESP32-S3: measured per architecture (bench); AR-X (not on the chip) from its
    MACs at the measured MLP rate (both dense int8-style matrix products); fallback: LSTM time scaled by MACs."""
    if name == "persistence":
        return 0.0
    lat = measured_latency()
    if name in lat:
        return lat[name]
    if name == "linear" and "mlp" in lat:
        return lat["mlp"] * macs / cm.macs("mlp")
    return em.T_INF_LSTM * macs / cm.macs("lstm")


def run_var(var):
    d = lh.data(var)
    n_tr, n_va = d["split"]
    a, b = n_va, len(d["y"])
    _, _, ts = cm.windows(d, a, b)
    ytrue = d["y"][ts[:, None] + np.arange(lh.H)].astype(np.float64)
    res = {"var": var, "col": VARS[var], "unit": d["unit"], "scale": float(d["scale"]), "samples": b - a,
           "models": {}}
    for name in MODELS:
        R = res["models"][name] = {"seeds": {}}
        for s in (SEEDS if name in NN else [None]):
            f = make(var, name, s)
            R["macs"], R["t_inf_s"] = int(f.macs), t_inf(name, f.macs)
            err = np.abs(f.forecast(ts) - ytrue)
            S = R["seeds"][str(s)] = {"mae": float(err.mean()), "mae_h1": float(err[:, 0].mean())}
            for e in cm.EPS_LIST:
                for mode in MODES:
                    r = lh.dps(f, a, b, e, mode)
                    S.setdefault(str(e), {})[mode] = {"tx": float(r["tx"].mean()), "inf": r["n_inf"] / (b - a),
                                                      "mae": r["mae"], "max_err": r["max_err"],
                                                      "ok": bool(r["max_err"] <= e * d["scale"] + 1e-9)}
        vals = list(R["seeds"].values())
        for k in ("mae", "mae_h1"):
            x = np.array([v[k] for v in vals])
            R[k], R[k + "_std"] = float(x.mean()), float(x.std())
            R[k + "_pct"] = 100 * R[k] / res["scale"]
        for e in map(str, cm.EPS_LIST):
            R[e] = {}
            for mode in MODES:
                tx = np.array([v[e][mode]["tx"] for v in vals])
                R[e][mode] = {"tx": float(tx.mean()), "tx_std": float(tx.std()),
                              "inf": float(np.mean([v[e][mode]["inf"] for v in vals])),
                              "all_ok": all(v[e][mode]["ok"] for v in vals)}
        print(f"[{cm.DATASET} {cm.STEP} {var}] {name} done: MAE {R['mae']:.3f} {d['unit']}", flush=True)
    return res


def energy(per_var, sph):
    """Adds mJ/h and saving vs periodic per radio to every entry. -> means over the COMMON variables."""
    E_tx = e_tx()
    E_cpu = em.V * em.I_CPU_INF
    summ = {}
    for var, v in per_var.items():
        for name, R in v["models"].items():
            for e in map(str, cm.EPS_LIST):
                for mode in MODES:
                    x = R[e][mode]
                    ti = t_inf(name, R["macs"])
                    x["mJ_h"] = {r: 1e3 * sph * (x["inf"] * E_cpu * ti + x["tx"] * E_tx[r]) for r in RADIOS}
                    x["saving"] = {r: 1 - x["mJ_h"][r] / (1e3 * sph * E_tx[r]) for r in RADIOS}
                    if var in COMMON:
                        summ.setdefault(name, {}).setdefault(e, {}).setdefault(mode, []).append(x)
    mean = lambda xs, f: float(np.mean([f(x) for x in xs]))
    out = {"samples_per_h": sph, "periodic_mJ_h": {r: 1e3 * sph * E_tx[r] for r in RADIOS}, "models": {}}
    for name, by_e in summ.items():
        out["models"][name] = {
            "mae_pct": float(np.mean([per_var[v]["models"][name]["mae_pct"] for v in per_var if v in COMMON])),
            **{e: {mode: {"tx": mean(xs, lambda x: x["tx"]), "inf": mean(xs, lambda x: x["inf"]),
                          "mJ_h": {r: mean(xs, lambda x: x["mJ_h"][r]) for r in RADIOS},
                          "saving": {r: mean(xs, lambda x: x["saving"][r]) for r in RADIOS}}
                   for mode, xs in by_m.items()} for e, by_m in by_e.items()}}
    return out


def esp32_section():
    R = bench_records()
    if not R:
        return ["## ESP32-S3 (measured)", "", "_bench not captured_", ""]
    info = next(r for r in R if r["type"] == "info")
    p1 = next((r for r in R if r["type"] == "phase1_done"), {})
    md = ["## ESP32-S3 deployment (measured on the chip, firmware bench.cc, SOLETE hourly test replay)", "",
          f"ESP32-S3 at {info['cpu_mhz']} MHz, ESP-NN, TFLite Micro int8; replay of {info['replay_hours']} test hours per "
          f"variable. Every DPS run (5 variables x 3 architectures x 3 eps x hourly / anchored) and every node scenario "
          f"reproduced the PC simulation exactly (messages, inferences and CRC-32 of every model output): "
          f"{sum(r.get('match', 0) for r in R if r['type'] in ('dps', 'node'))} of "
          f"{sum(1 for r in R if r['type'] in ('dps', 'node'))} runs match (all_match = {p1.get('all_match')}).", "",
          "| Architecture | Model (flash) | Tensor arena | Heap per model | Interpreter init | Inference mean | min | max | MACs |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in NN:
        M = [r for r in R if r["type"] == "model" and r["kind"] == k]
        Lt = [r for r in R if r["type"] == "latency" and r["kind"] == k]
        if not M:
            continue
        md.append(f"| {LABEL[k]} | {np.mean([m['model_bytes'] for m in M]) / 1024:.1f} kB | "
                  f"{np.mean([m['arena_used'] for m in M]) / 1024:.2f} kB | {np.mean([m['heap_per_model'] for m in M]) / 1024:.1f} kB | "
                  f"{np.mean([m['init_us_mean'] for m in M]) / 1e3:.2f} ms | {np.mean([x['mean_us'] for x in Lt]) / 1e3:.2f} ms | "
                  f"{min(x['min_us'] for x in Lt) / 1e3:.2f} ms | {max(x['max_us'] for x in Lt) / 1e3:.1f} ms | {cm.macs(k)} |")
    md += ["", f"Internal heap free after loading all {sum(1 for r in R if r['type'] == 'model')} models: "
           f"{p1.get('heap_internal_free', 0) / 1024:.0f} kB (minimum {p1.get('heap_internal_min', 0) / 1024:.0f} kB); "
           f"at start {info['heap_internal_free'] / 1024:.0f} kB.", ""]
    w = next((r for r in R if r["type"] == "wake"), None)
    if w:
        ns, nr = w["silent"], w["replan"]
        boot, work = w["boot_us"], w["work_us"]
        md += ["Deep-sleep cycles (1 s timer sleep):", "",
               "| Hour type | Wake-up (deep sleep -> app) | Awake work | Wi-Fi IP | MQTT connected | PUBACK |",
               "|---|---:|---:|---:|---:|---:|",
               f"| silent hour (compare with plan) | {np.mean(boot[:ns]) / 1e3:.1f} ms | {np.mean(work[:ns]) / 1e3:.2f} ms | – | – | – |",
               f"| re-plan hour (TFLM init + 4 LSTM inferences) | {np.mean(boot[ns:ns + nr]) / 1e3:.1f} ms | "
               f"{np.mean(work[ns:ns + nr]) / 1e3:.1f} ms | – | – | – |"]
        nw = w["wifi"]
        if nw:
            idx = list(range(ns + nr, ns + nr + nw))
            halves = [("message, default connect (DHCP, scan)", idx[:nw // 2]), ("message, fast reconnect (static IP, stored channel/BSSID)", idx[nw // 2:])]
            for name, ii in halves:
                if not ii:
                    continue
                f = lambda key: np.mean([w[key][i] for i in ii if w[key][i] > 0]) / 1e3
                md.append(f"| {name} | {np.mean([boot[i] for i in ii]) / 1e3:.1f} ms | {f('work_us'):.0f} ms | "
                          f"{f('wifi_ip_us'):.0f} ms | {f('mqtt_conn_us'):.0f} ms | {f('mqtt_puback_us'):.0f} ms |")
        wt = wifi_times()
        E = e_tx()
        md += ["", f"Energy of one message used below: Wi-Fi {1e3 * E['Wi-Fi']:.0f} mJ (measured {wt[0]:.2f} s to PUBACK), "
               f"Wi-Fi fast {1e3 * E['Wi-Fi fast']:.0f} mJ ({wt[1]:.2f} s), BLE {1e3 * E['BLE']:.2f} mJ, LoRa SF7 "
               f"{1e3 * E['LoRa SF7']:.2f} mJ, LoRa SF12 {1e3 * E['LoRa SF12']:.1f} mJ (datasheet currents; Wi-Fi with "
               f"{100 * em.ASSUME['wifi_tx_duty']:.0f} % PA duty). Energy of one inference: " + ", ".join(
                   f"{LABEL[k]} {1e3 * em.V * em.I_CPU_INF * v:.2f} mJ" for k, v in measured_latency().items()) + ".", ""] if wt else [""]
    md += live_section()
    return md


def live_section():
    p = OUT / "live_mqtt.json"
    if not p.exists():
        return []
    J = json.loads(p.read_text())
    E = e_tx()
    md = ["### Live deployment over Wi-Fi + MQTT", "",
          "ESP32-S3 running the DPS node firmware (hourly DPS, int8 LSTM, ε = 10 %) on the SOLETE test split "
          f"({J['hour_ms']} ms per data hour), publishing over Wi-Fi to Mosquitto; dps_server.py reconstructs every hour "
          f"from the same int8 models. {J.get('replay') or ''}", "",
          "| Variable | Hours | Messages sent | Messages % | PC simulation | Reconstruction MAE | max error | ε | ε violations | buffer CRC ok / bad | Inference on chip | Energy saving (Wi-Fi, Wi-Fi fast) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v, r in J["vars"].items():
        e_inf = em.V * em.I_CPU_INF * r["sensor"]["inf_us_mean"] * 1e-6        # one inference every hour (hourly DPS)
        sav = lambda k: 100 * (1 - (e_inf + r["tx"] / r["hours"] * E[k]) / E[k])
        md.append(f"| {v} | {r['hours']} | {r['tx']} | {r['tx_pct']:.1f} | {r['tx_offline']} | {r['mae']:.3f} {r['unit']} | "
                  f"{r['max_err']:.3f} | {r['eps']:.3f} | {r['violations']} | {r['sync_ok']} / {r['sync_bad']} | "
                  f"{r['sensor']['inf_us_mean'] / 1e3:.1f} ms | {sav('Wi-Fi'):.1f} % / {sav('Wi-Fi fast'):.1f} % |")
    md += ["", "Energy saving of the live run = 1 - (E_inf + messages/h * E_tx) / E_tx with the measured inference time "
           "and the measured Wi-Fi message time (vs sending every hour).", ""]
    return md


def fmt_e(e):
    return f"{round(float(e) * 100)} %"


def report():
    md = ["# Embedded DPS: forecasting accuracy, transmitted messages and estimated energy", "",
          "TEST split. Networks int8 (bit-exact with TFLite Micro on the ESP32-S3), mean over 5 seeds. "
          "DPS: single variable, anchored 24-step plan with re-basing. Dataset rows = mean over temperature, "
          "humidity, pressure and wind speed (the variables all three datasets share). Energy per variable and hour "
          "without sensing / deep sleep (equal in all schemes): E = inferences * E_inf + messages * E_tx; E_inf from "
          "the int8 inference time measured on the ESP32-S3 per architecture (" + ", ".join(
              f"{LABEL[k]} {1e3 * v:.2f} ms" for k, v in measured_latency().items()) + "; AR-X from its MACs at the MLP "
          "rate) at 87.9 mA, 3.3 V; E_tx from datasheet currents (energy_model.py). Saving = 1 - E / E_periodic, where periodic "
          "sends every sample (1 / h hourly, 3 / h at 20 min, 6 / h at 10 min). At 20 / 10 min the model window is 24 steps = 8 / 4 h and every "
          "dataset is cut to its last 15 months (= all of SOLETE).", ""]
    best_rows = []
    for step, sname in STEPS.items():
        for ds, title in DATASETS.items():
            p = json_path(ds, step)
            md += [f"## {title}, {sname}", ""]
            if not p.exists():
                md += ["_not computed_", ""]
                continue
            J = json.loads(p.read_text())
            PV = J["per_var"]
            S = energy(PV, J["summary"]["samples_per_h"])     # recomputed: uses the latest ESP32 latencies
            v0 = next(iter(PV.values()))
            md += [f"Test: {v0['samples']} samples ({v0['samples'] // S['samples_per_h']} h).", "",
                   "**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):", "",
                   "| Variable | " + " | ".join(LABEL[m] for m in MODELS) + " | best model | best network vs strongest baseline (MAE, + = network better) |",
                   "|---|" + "---:|" * len(MODELS) + "---|---:|"]
            for v in PV.values():
                M = v["models"]
                bm = min(MODELS, key=lambda m: M[m]["mae"])
                bb = min(BASE, key=lambda m: M[m]["mae"])
                bn = min(NN, key=lambda m: M[m]["mae"])
                gain = 100 * (1 - M[bn]["mae"] / M[bb]["mae"])
                md.append(f"| {v['col']} | " + " | ".join(
                    (f"**{M[m]['mae']:.3f}**" if m == bm else f"{M[m]['mae']:.3f}") +
                    (f" ± {M[m]['mae_std']:.3f}" if m in NN else "") for m in MODELS) +
                    f" | {LABEL[bm]} | {LABEL[bn]} {gain:+.1f} % vs {LABEL[bb]} |")
            md += ["", "**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):", "",
                   "| ε | Model | Messages % | Re-plans / day | " + " | ".join(f"{r}" for r in RADIOS) + " |",
                   "|---|---|---:|---:|" + "---:|" * len(RADIOS)]
            sph = S["samples_per_h"]
            for e in map(str, cm.EPS_LIST):
                md.append(f"| {fmt_e(e)} | {LABEL['periodic']} | 100.0 | 0 | " +
                          " | ".join(f"{S['periodic_mJ_h'][r]:.2f} (0 %)" for r in RADIOS) + " |")
                best = {r: min(MODELS, key=lambda m: S["models"][m][e]["rebase"]["mJ_h"][r]) for r in RADIOS}
                for m in MODELS:
                    x = S["models"][m][e]["rebase"]
                    cell = lambda r: (f"**{x['mJ_h'][r]:.2f} ({100 * x['saving'][r]:.1f} %)**" if best[r] == m
                                      else f"{x['mJ_h'][r]:.2f} ({100 * x['saving'][r]:.1f} %)")
                    md.append(f"| | {LABEL[m]} | {100 * x['tx']:.1f} | {24 * sph * x['inf']:.1f} | " +
                              " | ".join(cell(r) for r in RADIOS) + " |")
            md += ["", "**Messages % per variable** (anchored + re-basing; ± std over seeds):", "",
                   "| Variable | ε | " + " | ".join(LABEL[m] for m in MODELS) + " | fewest |",
                   "|---|---|" + "---:|" * len(MODELS) + "---|"]
            for v in PV.values():
                for e in map(str, cm.EPS_LIST):
                    M = v["models"]
                    bm = min(MODELS, key=lambda m: M[m][e]["rebase"]["tx"])
                    md.append(f"| {v['col']} | {fmt_e(e)} | " + " | ".join(
                        f"{100 * M[m][e]['rebase']['tx']:.1f}" +
                        (f" ± {100 * M[m][e]['rebase']['tx_std']:.1f}" if m in NN else "") for m in MODELS) +
                        f" | {LABEL[bm]} |")
                M = v["models"]
                best_rows.append((sname, title.split(" (")[0], v["col"], min(MODELS, key=lambda m: M[m]["mae"]),
                                  [min(MODELS, key=lambda m: M[m][e]["rebase"]["tx"]) for e in map(str, cm.EPS_LIST)]))
            md.append("")
    md += esp32_section()
    md += ["## Best-performing architecture per target", "",
           "| Step | Dataset | Variable | lowest forecast MAE | fewest messages ε 2 % | ε 5 % | ε 10 % |",
           "|---|---|---|---|---|---|---|"]
    for sname, ds, col, bm, bt in best_rows:
        md.append(f"| {sname} | {ds} | {col} | {LABEL[bm]} | " + " | ".join(LABEL[m] for m in bt) + " |")
    out = OUT / "dps_energy.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    avail = [v for v in VARS if VARS[v] in cm.TARGETS and (cm.STEP == "1h" or v in COMMON)]
    ap.add_argument("--vars", nargs="+", default=avail, choices=avail)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--report", action="store_true", help="only build out/dps_energy.md from the json files")
    ap.add_argument("--no-arx", action="store_true", help="leave the AR-X baseline out (persistence is the only baseline)")
    args = ap.parse_args()
    if args.no_arx:
        global BASE, MODELS
        BASE = ("persistence",)
        MODELS = BASE + NN
    if args.report:
        return report()
    with Pool(min(args.jobs, len(args.vars))) as p:
        per_var = {r["var"]: r for r in p.map(run_var, args.vars)}
    res = {"dataset": cm.DATASET, "step": cm.STEP, "eps": list(cm.EPS_LIST), "seeds": list(SEEDS),
           "per_var": per_var, "summary": energy(per_var, cm.STEPS_PER_H)}
    p = json_path(cm.DATASET, cm.STEP)
    p.write_text(json.dumps(res, indent=1))
    print(f"-> {p}")
    report()


if __name__ == "__main__":
    main()
