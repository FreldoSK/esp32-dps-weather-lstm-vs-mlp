"""Chapter tables (Markdown) from the experiment outputs, so every number in the text is reproducible:

  out/long_horizon.json      long_horizon.py   forecasting + DPS (bit-exact int8, TEST replay), SOLETE
  out/jena/long_horizon.json DPS_DATASET=jena long_horizon.py   the same for Jena Climate (no GHI)
  out/esp32_bench.json       bench_capture.py  measured on the ESP32-S3 (benchmark firmware)
  out/size.json, comp.json   idf.py size       flash / RAM of the DPS node firmware
  out/energy_reference.json  energy_model.py --reference-only

  .venv\\Scripts\\python make_tables.py      -> out/chapter_tables.md
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("out")
NAMES = {"temp": "Temperature", "hum": "Humidity", "pres": "Pressure", "wind": "Wind speed", "ghi": "GHI"}
UNITS = {"temp": "°C", "hum": "–", "pres": "hPa", "wind": "m/s", "ghi": "kW/m²"}
BASE = ("persistence",)          # the only baseline; as a DPS it is send-on-delta (SoD)
BNAME = {"persistence": "Persistence"}
DNAME = {"persistence": "SoD", "mlp": "MLP", "lstm": "LSTM"}     # names in the DPS / node tables
COMMON = ("temp", "hum", "pres", "wind")                          # hourly variables in both datasets
DATASETS = (("SOLETE", "long_horizon.json"), ("Jena Climate", "jena/long_horizon.json"))


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=3):
    return f"{x:.{d}f}"


def test_hours(LH):
    r = next(iter(LH["per_var"].values()))
    return r["dps"]["test"]["persistence"][str(LH["eps"][0])]["anchored"]["hours"]


def t_forecast(LH, md, ds):
    seeds = LH["seeds"]
    md.append(f"### Table A ({ds}). Forecasting accuracy, 24 h horizon (TEST, MAE over h = 1…24)\n")
    md.append("int8 networks: mean ± std over 5 seeds. Best model per target chosen on VAL. "
              "Δ = network − persistence (block bootstrap, 168 h blocks, 95 % CI).\n")
    md.append("| Target | " + " | ".join(BNAME[b] for b in BASE) + " | MLP (int8) | LSTM (int8) | best (VAL) | "
              "Δ best net vs persistence [95 % CI] |")
    md.append("|" + "---|" * (len(BASE) + 5))
    best = {}
    for v, r in LH["per_var"].items():
        T, V = r["forecast"]["test"], r["forecast"]["val"]
        nn = {m: [T[f"{m}/{s}"]["mae"] for s in seeds] for m in ("mlp", "lstm")}
        cand = {b: V[b]["mae"] for b in BASE} | {m: float(np.mean([V[f"{m}/{s}"]["mae"] for s in seeds]))
                                                for m in ("mlp", "lstm")}
        bv = min(cand, key=cand.get)
        bnet = min(("mlp", "lstm"), key=lambda m: cand[m])
        bb = r["best_baseline_forecast"]
        mu, lo, hi, p = r["forecast_stats"][f"{bnet}_vs_{bb}"]
        best[v] = (bv, bnet, bb, mu, lo, hi)
        cells = [fmt(T[b]["mae"]) for b in BASE] + [f"{np.mean(nn[m]):.3f} ± {np.std(nn[m]):.3f}" for m in ("mlp", "lstm")]
        md.append(f"| {NAMES[v]} [{UNITS[v]}] | " + " | ".join(cells) + f" | {bv} | {bnet.upper()} vs {BNAME[bb]}: "
                  f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    md.append("")
    md.append(f"### Table B ({ds}). MAE by forecast horizon (TEST, deployed seeds)\n")
    md.append("| Target | Model | h = 1 | h = 6 | h = 12 | h = 24 |")
    md.append("|---|---|---|---|---|---|")
    for v, r in LH["per_var"].items():
        T = r["forecast"]["test"]
        dep = r["deployed_seed"]
        for name, key in [(BNAME[r["best_baseline_forecast"]], r["best_baseline_forecast"]),
                          ("MLP", f"mlp/{dep['mlp']}"), ("LSTM", f"lstm/{dep['lstm']}")]:
            h = T[key]["mae_h"]
            md.append(f"| {NAMES[v]} | {name} | " + " | ".join(fmt(h[i]) for i in (0, 5, 11, 23)) + " |")
    md.append("")
    return best


def t_dps(LH, md, ds):
    md.append(f"### Table C ({ds}). Transmitted messages per variable (TEST replay, {test_hours(LH)} h, "
              "deployed int8 models)\n")
    md.append("Messages in % of hours (reduction vs periodic sending = 100 % − value). Inferences per day in "
              "parentheses. SoD = send-on-delta (persistence DPS, no inference).\n")
    for e in map(str, LH["eps"]):
        md.append(f"**ε = {float(e):.0%} of the range**\n")
        md.append("| Target | SoD | MLP hourly | MLP anchored | LSTM hourly | LSTM anchored |")
        md.append("|---|---|---|---|---|---|")
        for v, r in LH["per_var"].items():
            D = r["dps"]["test"]
            cells = [f"{100 * D['persistence'][e]['anchored']['tx']:.1f}"]
            for m in ("mlp", "lstm"):
                for mode in ("hourly", "anchored"):
                    x = D[f"{m}/{r['deployed_seed'][m]}"][e][mode]
                    cells.append(f"{100 * x['tx']:.1f} ({24 * x['n_inf'] / x['hours']:.1f}/d)")
            md.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
        md.append("")
    md.append("Anchored DPS over all 5 seeds (mean ± std of messages %):\n")
    md.append("| Target | " + " | ".join(f"{m} ε={float(e):.0%}" for m in ("MLP", "LSTM") for e in LH["eps"]) + " |")
    md.append("|---|" + "---|" * (2 * len(LH["eps"])))
    for v, r in LH["per_var"].items():
        D = r["dps"]["test"]
        cells = []
        for m in ("mlp", "lstm"):
            for e in map(str, LH["eps"]):
                a = [100 * D[f"{m}/{s}"][e]["anchored"]["tx"] for s in LH["seeds"]]
                cells.append(f"{np.mean(a):.1f} ± {np.std(a):.1f}")
        md.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    md.append("")


def t_node(LH, md, ds):
    for lbl in LH["node"]:
        vs = ", ".join(NAMES[v] for v in LH["node_vars"][lbl])
        md.append(f"### Table D ({ds}, {lbl}). Node with {len(LH['node_vars'][lbl])} variables ({vs}), "
                  "one message per hour\n")
        md.append("| ε | Model | Mode | Messages % | Reduction vs periodic | Values / h | Inferences / h |")
        md.append("|---|---|---|---|---|---|---|")
        for e, by_m in LH["node"][lbl].items():
            for m, by_mode in by_m.items():
                for mode, x in by_mode.items():
                    md.append(f"| {float(e):.0%} | {DNAME.get(m, m)} | {mode} | {100 * x['packets']:.1f} | "
                              f"{100 * (1 - x['packets']):.1f} % | {x['values']:.2f} | {x['inf_per_h']:.2f} |")
        md.append("")


def t_compare(runs, md):
    """SOLETE vs Jena on the same hourly variables: SoD vs anchored MLP / LSTM (deployed seeds), and the
    nodes that exist in both datasets (piggyback for the networks, the better SoD mode)."""
    if len(runs) < 2:
        return
    names = [ds for ds, _ in runs]
    md.append("### Table G. SOLETE vs Jena Climate, same hourly variables (TEST, messages %)\n")
    md.append("SoD = send-on-delta; networks = anchored DPS, deployed int8 seed. "
              f"TEST: {' / '.join(f'{ds} {test_hours(LH)} h' for ds, LH in runs)}.\n")
    md.append("| Target | ε | " + " | ".join(f"{ds} {k}" for ds in names for k in ("SoD", "MLP", "LSTM")) + " |")
    md.append("|---|---|" + "---|" * (3 * len(runs)))
    for v in COMMON:
        for e in map(str, runs[0][1]["eps"]):
            cells = []
            for _, LH in runs:
                r = LH["per_var"].get(v)
                if r is None:
                    cells += ["–"] * 3
                    continue
                D = r["dps"]["test"]
                vals = [D["persistence"][e]["anchored"]["tx"]] + \
                       [D[f"{m}/{r['deployed_seed'][m]}"][e]["anchored"]["tx"] for m in ("mlp", "lstm")]
                best = min(vals)
                cells += [f"**{100 * x:.1f}**" if x == best else f"{100 * x:.1f}" for x in vals]
            md.append(f"| {NAMES[v]} | {float(e):.0%} | " + " | ".join(cells) + " |")
    md.append("")
    for lbl in ("node3", "node4w"):
        if not all(lbl in LH["node"] for _, LH in runs):
            continue
        vs = ", ".join(NAMES[v] for v in runs[0][1]["node_vars"][lbl])
        md.append(f"**Node {lbl} ({vs}), packets %** (SoD: better of independent / piggyback; networks: piggyback)\n")
        md.append("| ε | " + " | ".join(f"{ds} {k}" for ds in names for k in ("SoD", "MLP", "LSTM")) + " |")
        md.append("|---|" + "---|" * (3 * len(runs)))
        for e in map(str, runs[0][1]["eps"]):
            cells = []
            for _, LH in runs:
                N = LH["node"][lbl][e]
                vals = [min(x["packets"] for x in N["persistence"].values()),
                        N["mlp"]["piggyback"]["packets"], N["lstm"]["piggyback"]["packets"]]
                best = min(vals)
                cells += [f"**{100 * x:.1f}**" if x == best else f"{100 * x:.1f}" for x in vals]
            md.append(f"| {float(e):.0%} | " + " | ".join(cells) + " |")
        md.append("")


def t_esp32(B, size, comp, md):
    md.append("### Table E. ESP32-S3 measurements (240 MHz, ESP-NN, TFLite Micro)\n")
    if not B:
        md.append("_no benchmark data (out/esp32_bench.json)_\n")
        return
    info = next(r for r in B if r["type"] == "info")
    done = next((r for r in B if r["type"] == "phase1_done"), None)
    lat = {(r["var"], r["kind"]): r for r in B if r["type"] == "latency"}
    mod = {(r["var"], r["kind"]): r for r in B if r["type"] == "model"}
    md.append("| Target | Model | Model size [B] | Arena used [B] | Init (AllocateTensors) [ms] | "
              "Inference mean [ms] | min | max | invocations |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for (v, k), r in lat.items():
        m = mod[(v, k)]
        md.append(f"| {NAMES[v]} | {k.upper()} | {m['model_bytes']} | {m['arena_used']} | {m['init_us_mean'] / 1e3:.2f} | "
                  f"{r['mean_us'] / 1e3:.2f} | {r['min_us'] / 1e3:.2f} | {r['max_us'] / 1e3:.2f} | {r['n']} |")
    dps = [r for r in B if r["type"] in ("dps", "node")]
    nm = sum(r["match"] for r in dps)
    md.append(f"\nOn-chip replay: {nm} / {len(dps)} DPS runs reproduce the offline results exactly "
              f"(messages, inferences, CRC-32 of all model outputs); internal heap free after setup "
              f"{done['heap_internal_free'] if done else '?'} B (minimum {done['heap_internal_min'] if done else '?'} B).\n")
    w = next((r for r in B if r["type"] == "wake"), None)
    if w:
        S, R = w["silent"], w["replan"]
        boot = [x for x in w["boot_us"] if x > 0]
        wd = next((r for r in B if r["type"] == "wake_default_boot"), None)
        if wd:
            md.append(f"Wake-up from deep sleep with the default ESP-IDF boot (image validation, boot logs): "
                      f"{np.median([x for x in wd['boot_us'] if x > 0]) / 1e3:.1f} ms; with "
                      "CONFIG_BOOTLOADER_SKIP_VALIDATE_IN_DEEP_SLEEP and logs off: see below.\n")
        md.append(f"Deep-sleep cycle (median): wake-up {np.median(boot) / 1e3:.1f} ms; silent hour work "
                  f"{np.median(w['work_us'][:S]) / 1e3:.3f} ms; re-plan hour (TFLM init + 4 LSTM inferences) "
                  f"{np.median(w['work_us'][S:S + R]) / 1e3:.1f} ms.")
        pub = [x for x in w["mqtt_puback_us"][S + R:] if x > 0]
        ip = [x for x in w["wifi_ip_us"][S + R:] if x > 0]
        if pub:
            md.append(f" One MQTT message from deep sleep: IP after {np.median(ip) / 1e3:.0f} ms, PUBACK after "
                      f"{np.median(pub) / 1e3:.0f} ms (median of {len(pub)}; range {min(pub) / 1e3:.0f}–{max(pub) / 1e3:.0f} ms).")
        else:
            md.append(" Wi-Fi/MQTT message from deep sleep: not measured (no network during the benchmark).")
        md.append("\n")
    if size:
        L = {x["name"]: x for x in size["layout"]}
        md.append("Firmware of the DPS node (`idf.py size`): flash code "
                  f"{L['Flash Code']['used'] / 1024:.1f} kB, flash data {L['Flash Data']['used'] / 1024:.1f} kB, "
                  f"internal RAM (DIRAM) {L['DIRAM']['used'] / 1024:.1f} of {L['DIRAM']['total'] / 1024:.1f} kB static, "
                  f"image {size['total_size'] / 1024:.1f} kB.")
    if comp:
        g = {"tflm": 0, "nn": 0, "app": 0}
        for n, v in comp.items():
            s = sum(v["memory_types"].get(t, {}).get("size", 0) for t in ("Flash Code", "Flash Data"))
            if "tflite" in n:
                g["tflm"] += s
            elif "esp-nn" in n:
                g["nn"] += s
            elif n.endswith("libmain.a"):
                g["app"] += s
        md.append(f" Of that: TFLite Micro {g['tflm'] / 1024:.1f} kB, ESP-NN {g['nn'] / 1024:.1f} kB, application incl. "
                  f"5 models, lookup tables and the replay data {g['app'] / 1024:.1f} kB.\n")


def t_energy(E, md):
    md.append("### Table F. Energy of the reference node (ESP32-S3 + SHT40 + LPS22HB + BH1750, Wi-Fi + MQTT)\n")
    if not E:
        md.append("_no energy data_\n")
        return
    M = E["measured"]
    md.append(f"Per hour: deep-sleep floor {1e3 * E['E_floor_h']:.1f} mJ, wake-up {1e3 * E['E_wake']:.2f} mJ, "
              f"measurement {1e3 * E['E_sense']:.3f} mJ, inference event per variable "
              f"(LSTM {1e3 * E['E_inf_event']['lstm']:.2f} mJ, MLP {1e3 * E['E_inf_event']['mlp']:.2f} mJ), "
              f"one MQTT message {1e3 * E['E_msg']:.0f} mJ ({E['wifi_source']}). Times measured on the chip, currents "
              "from datasheets.\n")
    md.append("| ε | Scheme | Messages % | Inferences / h | Energy [mJ/h] | Saving vs periodic | Saving vs SoD |")
    md.append("|---|---|---|---|---|---|---|")
    for e, rows in E["rows"].items():
        for k, x in rows.items():
            k = " ".join(DNAME.get(w, w) for w in k.split())
            md.append(f"| {float(e):.0%} | {k} | {100 * x['messages']:.1f} | {x['inf_per_h']:.2f} | {x['mJ_per_h']:.1f} | "
                      f"{100 * x['saving_vs_periodic']:.1f} % | {100 * x['saving_vs_persistence']:.1f} % |")
    md.append("")


def main():
    B = load("esp32_bench.json")
    md = ["# Results tables (generated by make_tables.py)\n"]
    runs = [(ds, LH) for ds, f in DATASETS if (LH := load(f))]
    for ds, LH in runs:
        md.append(f"## {ds}\n")
        t_forecast(LH, md, ds)
        t_dps(LH, md, ds)
        t_node(LH, md, ds)
    t_compare(runs, md)
    t_esp32(B, load("size.json"), load("comp.json"), md)
    t_energy(load("energy_reference.json"), md)
    p = OUT / "chapter_tables.md"
    p.write_text("\n".join(md), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
