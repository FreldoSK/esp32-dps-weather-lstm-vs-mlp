"""Chapter tables (Markdown) from the experiment outputs, so every number in the text is reproducible:

  out/long_horizon.json      long_horizon.py   forecasting + DPS (bit-exact int8, TEST replay)
  out/esp32_bench.json       bench_capture.py  measured on the ESP32-S3 (benchmark firmware)
  out/size.json, comp.json   idf.py size       flash / RAM of the DPS node firmware
  out/energy_reference.json  energy_model.py --reference-only
  out/jena/long_horizon.json DPS_DATASET=jena long_horizon.py  second dataset -> tables A-J..D-J and G
  out/nrel/long_horizon.json DPS_DATASET=nrel long_horizon.py  third dataset  -> tables A-N..D-N and G

  .venv\\Scripts\\python make_tables.py      -> out/chapter_tables.md
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("out")
NAMES = {"temp": "Temperature", "hum": "Humidity", "pres": "Pressure", "wind": "Wind speed", "ghi": "GHI"}
UNITS = {"temp": "°C", "hum": "–", "pres": "hPa", "wind": "m/s", "ghi": "kW/m²"}
BASE = ("persistence", "linex", "nlms", "seasonal24", "climatology", "linear")
BNAME = {"persistence": "Send-on-delta (persistence)", "linex": "Send-on-delta + lin. extrap.", "nlms": "NLMS",
         "seasonal24": "Seasonal (24 h)", "climatology": "Climatology", "linear": "Linear AR-X",
         "mlp": "MLP", "lstm": "LSTM"}


def bases(LH):
    """Baselines present in this long_horizon.json (older files lack linex / nlms)."""
    r = next(iter(LH["per_var"].values()))
    return tuple(b for b in BASE if b in r["forecast"]["val"])


MNAME = {"hourly": "hourly", "anchored": "anchored", "rebase": "re-based"}


def base_modes(LH):
    """Protocols without per-hour inference present in this long_horizon.json (older files: anchored only)."""
    r = next(iter(LH["per_var"].values()))
    return tuple(m for m in ("anchored", "rebase") if m in r["dps"]["test"]["persistence"][str(LH["eps"][0])])


UNIT_EPS = {"temp": (1, "°C"), "hum": (100, "% RH"), "pres": (1, "hPa"), "wind": (1, "m/s"), "ghi": (1000, "W/m²")}


def eps_abs(LH, v, e):
    """Tolerance of level e for variable v in the stored units (new files: eps_abs table; older files with eps as a
    fraction of the range: the eps_abs each DPS entry stores)."""
    if "eps_abs" in LH:
        return LH["eps_abs"][v][[str(x) for x in LH["eps"]].index(str(e))]
    return LH["per_var"][v]["dps"]["test"]["persistence"][str(e)]["anchored"]["eps_abs"]


def eps_txt(LH, v, e):
    """'0.5 °C', '5 % RH', '50 W/m²' ..."""
    k, u = UNIT_EPS[v]
    return f"{k * eps_abs(LH, v, e):.2g} {u}"


def eps_head(LH, e, i=None):
    """Column header for an eps level: its name (new files) or the fraction of the range (older files)."""
    return str(e) if "eps_abs" in LH else f"{float(e):.0%} of range"


def eps_levels(LH, vs):
    """One line per level: 'loose: Temperature 2 °C, Humidity 10 % RH, ...'."""
    return "; ".join(f"{eps_head(LH, e)}: " + ", ".join(f"{NAMES[v]} {eps_txt(LH, v, e)}" for v in vs)
                     for e in LH["eps"])


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=3):
    return f"{x:.{d}f}"


def t_forecast(LH, md, tag=""):
    seeds, BS = LH["seeds"], bases(LH)
    md.append(f"### Table A{tag}. Forecasting accuracy, 24 h horizon (TEST, MAE over h = 1…24)\n")
    md.append("int8 networks: mean ± std over 5 seeds. Best model per target chosen on VAL. "
              "Δ = network − best baseline (block bootstrap, 168 h blocks, 95 % CI).\n")
    md.append("| Target | " + " | ".join(BNAME[b] for b in BS) + " | MLP (int8) | LSTM (int8) | best (VAL) | "
              "Δ best net vs best baseline [95 % CI] |")
    md.append("|" + "---|" * (len(BS) + 5))
    best = {}
    for v, r in LH["per_var"].items():
        T, V = r["forecast"]["test"], r["forecast"]["val"]
        nn = {m: [T[f"{m}/{s}"]["mae"] for s in seeds] for m in ("mlp", "lstm")}
        cand = {b: V[b]["mae"] for b in BS} | {m: float(np.mean([V[f"{m}/{s}"]["mae"] for s in seeds]))
                                              for m in ("mlp", "lstm")}
        bv = min(cand, key=cand.get)
        bnet = min(("mlp", "lstm"), key=lambda m: cand[m])
        bb = r["best_baseline_forecast"]
        mu, lo, hi, p = r["forecast_stats"][f"{bnet}_vs_{bb}"]
        best[v] = (bv, bnet, bb, mu, lo, hi)
        cells = [fmt(T[b]["mae"]) for b in BS] + [f"{np.mean(nn[m]):.3f} ± {np.std(nn[m]):.3f}" for m in ("mlp", "lstm")]
        md.append(f"| {NAMES[v]} [{UNITS[v]}] | " + " | ".join(cells) + f" | {bv} | {bnet.upper()} vs {BNAME[bb]}: "
                  f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    md.append("")
    md.append(f"### Table B{tag}. MAE by forecast horizon (TEST, deployed seeds)\n")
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


def t_dps(LH, md, tag=""):
    r0 = next(iter(LH["per_var"].values()))
    x0 = r0["dps"]["test"][f"mlp/{r0['deployed_seed']['mlp']}"][str(LH["eps"][0])]["hourly"]
    md.append(f"### Table C{tag}. Transmitted messages per variable (TEST replay, {x0['hours']} h, "
              "deployed int8 models)\n")
    md.append("Messages in % of hours (reduction vs periodic sending = 100 % − value). Inferences per day in "
              "parentheses. Best baseline chosen on VAL (anchored = same protocol, no inference)."
              + (" Re-based = anchored + re-basing of the silent hours after a transmission (long_horizon.rebase); "
                 "its baseline is the best baseline with re-basing." if "rebase" in base_modes(LH) else "") + "\n")
    bm = base_modes(LH)
    for e in map(str, LH["eps"]):
        md.append(f"**ε level: {eps_head(LH, e)}**\n")
        md.append("| Target | ε | " + " | ".join(f"best baseline {MNAME[b]}" for b in bm) + " | " +
                  " | ".join(f"{m.upper()} {MNAME[mode]}" for m in ("mlp", "lstm") for mode in ("hourly",) + bm) + " |")
        md.append("|---|---|" + "---|" * (len(bm) + 2 * (len(bm) + 1)))
        for v, r in LH["per_var"].items():
            D, Vd = r["dps"]["test"], r["dps"]["val"]
            cells = []
            for b_mode in bm:
                bb = min(bases(LH), key=lambda b: Vd[b][e][b_mode]["tx"])
                cells.append(f"{100 * D[bb][e][b_mode]['tx']:.1f} ({BNAME[bb]})")
            for m in ("mlp", "lstm"):
                for mode in ("hourly",) + bm:
                    x = D[f"{m}/{r['deployed_seed'][m]}"][e][mode]
                    cells.append(f"{100 * x['tx']:.1f} ({24 * x['n_inf'] / x['hours']:.1f}/d)")
            md.append(f"| {NAMES[v]} | {eps_txt(LH, v, e)} | " + " | ".join(cells) + " |")
        md.append("")
    for mode in bm:
        md.append(f"{MNAME[mode].capitalize()} DPS over all 5 seeds (mean ± std of messages %):\n")
        md.append("| Target | " + " | ".join(f"{m} ε {eps_head(LH, e)}" for m in ("MLP", "LSTM") for e in LH["eps"]) + " |")
        md.append("|---|" + "---|" * (2 * len(LH["eps"])))
        for v, r in LH["per_var"].items():
            D = r["dps"]["test"]
            cells = []
            for m in ("mlp", "lstm"):
                for e in map(str, LH["eps"]):
                    a = [100 * D[f"{m}/{s}"][e][mode]["tx"] for s in LH["seeds"]]
                    cells.append(f"{np.mean(a):.1f} ± {np.std(a):.1f}")
            md.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
        md.append("")


def t_node(LH, md, tag=""):
    for lbl in LH["node"]:
        vs = ", ".join(NAMES[v] for v in LH["node_vars"][lbl])
        md.append(f"### Table D{tag} ({lbl}). Node with {len(LH['node_vars'][lbl])} variables ({vs}), one message per hour\n")
        md.append(f"ε per variable: {eps_levels(LH, LH['node_vars'][lbl])}.\n")
        md.append("| ε | Model | Mode | Messages % | Reduction vs periodic | Values / h | Inferences / h |")
        md.append("|---|---|---|---|---|---|---|")
        for e, by_m in LH["node"][lbl].items():
            for m, by_mode in by_m.items():
                for mode, x in by_mode.items():
                    md.append(f"| {eps_head(LH, e)} | {BNAME.get(m, m)} | {mode} | {100 * x['packets']:.1f} | "
                              f"{100 * (1 - x['packets']):.1f} % | {x['values']:.2f} | {x['inf_per_h']:.2f} |")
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


def t_energy(E, md, LH=None):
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
    if LH:   # energy_model.py still uses eps as a fraction of the SOLETE range -> show it in physical units
        vs = [v for v in ("temp", "hum", "pres", "ghi") if v in LH["per_var"]]
        md.append("ε per variable: " + "; ".join(
            f"{float(e):.0%} of range: " + ", ".join(
                f"{NAMES[v]} {UNIT_EPS[v][0] * float(e) * LH['per_var'][v]['scale']:.2g} {UNIT_EPS[v][1]}" for v in vs)
            for e in E["rows"]) + ".\n")
    md.append("| ε | Scheme | Messages % | Inferences / h | Energy [mJ/h] | Saving vs periodic | Saving vs send-on-delta |")
    md.append("|---|---|---|---|---|---|---|")
    for e, rows in E["rows"].items():
        for k, x in rows.items():
            md.append(f"| {float(e):.0%} | {k} | {100 * x['messages']:.1f} | {x['inf_per_h']:.2f} | {x['mJ_per_h']:.1f} | "
                      f"{100 * x['saving_vs_periodic']:.1f} % | {100 * x['saving_vs_persistence']:.1f} % |")
    md.append("")


def best_on_val(r, seeds):
    V = r["forecast"]["val"]
    cand = {b: V[b]["mae"] for b in BASE if b in V} | {m: float(np.mean([V[f"{m}/{s}"]["mae"] for s in seeds]))
                                            for m in ("mlp", "lstm")}
    return min(cand, key=cand.get)


def t_datasets(sets, md, mode="anchored", tag=""):
    """Table G: the same pipeline on every dataset, variables present in at least two of them."""
    md.append(f"### Table G{tag}. Generalisation: {', '.join(sets)} (TEST, {MNAME[mode]} DPS)\n")
    md.append(f"Best 24 h forecaster chosen on VAL; {MNAME[mode]} DPS messages in % of hours, mean over 5 seeds for "
              f"the networks; best baseline ({MNAME[mode]}, no inference) chosen on VAL per ε.\n")
    L0 = next(iter(sets.values()))
    eps = L0["eps"]
    md.append("| Target | Dataset | ε | best forecaster (VAL) | " +
              " | ".join(f"{k} {eps_head(L0, e)}" for e in eps for k in ("baseline", "MLP", "LSTM")) + " |")
    md.append("|---|---|---|---|" + "---|" * (3 * len(eps)))
    common = [v for v in NAMES if sum(v in LH["per_var"] for LH in sets.values()) >= 2]
    for v in common:
        for ds, LH in sets.items():
            if v not in LH["per_var"]:
                continue
            r = LH["per_var"][v]
            D, Vd = r["dps"]["test"], r["dps"]["val"]
            cells = []
            for e in map(str, LH["eps"]):
                bb = min(bases(LH), key=lambda b: Vd[b][e][mode]["tx"])
                cells.append(f"{100 * D[bb][e][mode]['tx']:.1f} ({BNAME[bb]})")
                for m in ("mlp", "lstm"):
                    cells.append(f"{100 * np.mean([D[f'{m}/{s}'][e][mode]['tx'] for s in LH['seeds']]):.1f}")
            et = " / ".join(eps_txt(LH, v, e) for e in LH["eps"])
            md.append(f"| {NAMES[v]} | {ds} | {et} | {best_on_val(r, LH['seeds'])} | " + " | ".join(cells) + " |")
    md.append("")


TRAIN_H = {"SOLETE": 7678, "Jena": 49089, "NREL": 24544}     # training hours (70 % split, compare_models logs)


def h_ranges(hs):
    """[1,2,3,7,8] -> '1–3, 7–8'."""
    out, start = [], None
    for i, h in enumerate(hs):
        if start is None:
            start = h
        if i == len(hs) - 1 or hs[i + 1] != h + 1:
            out.append(f"{start}" if start == h else f"{start}–{h}")
            start = None
    return ", ".join(out) if out else "none"


def dps_verdict(D, e, mode, seeds):
    """Network vs linear AR-X in DPS messages at eps e: the better network if all 5 seeds beat AR-X, AR-X if
    no seed of either network does, otherwise a tie. -> (cell text, 'net' | 'arx' | 'tie')."""
    a = D["linear"][e][mode]["tx"]
    k = {m: sum(D[f"{m}/{s}"][e][mode]["tx"] < a for s in seeds) for m in ("lstm", "mlp")}
    mean = {m: np.mean([D[f"{m}/{s}"][e][mode]["tx"] for s in seeds]) for m in ("lstm", "mlp")}
    best = min(("lstm", "mlp"), key=lambda m: mean[m])
    d = 100 * (mean[best] - a)
    if k[best] == len(seeds):
        return f"**{best.upper()}** {d:+.1f} pp (5/5)", "net"
    if max(k.values()) == 0:
        return f"AR-X ({best.upper()} {d:+.1f} pp)", "arx"
    return f"≈ ({best.upper()} {d:+.1f} pp, {k[best]}/5)", "tie"


def t_vs_arx(sets, md, mode="anchored", tag=""):
    """Table H: when does a network beat the strongest baseline (linear AR-X)?"""
    L0 = next(iter(sets.values()))
    eps = [str(e) for e in L0["eps"]]
    md.append(f"### Table H{tag}. When does a network beat linear AR-X? (TEST, {MNAME[mode]} DPS)\n")
    md.append("Forecast: best network − AR-X, MAE over 24 h, block bootstrap 95 % CI (168 h blocks); NET / AR-X = "
              "significant, ≈ = CI contains 0. Horizons: h where the better network (mean over seeds) has lower MAE "
              "than AR-X. DPS: messages, seed-mean difference of the better network vs AR-X in percentage points; "
              "**network** only if all 5 seeds send fewer messages than AR-X, AR-X if no seed does.\n")
    md.append("| Dataset (train h) | Target | ε | Forecast 24 h | Network better at h | " +
              " | ".join(f"DPS {eps_head(L0, e)}" for e in eps) + " |")
    md.append("|---|---|---|---|---|" + "---|" * len(eps))
    count = {i: {"net": 0, "tie": 0, "arx": 0} for i in range(len(eps))}
    for ds, LH in sets.items():
        S = LH["seeds"]
        for v, r in LH["per_var"].items():
            T, D = r["forecast"]["test"], r["dps"]["test"]
            st = {m: r["forecast_stats"][f"{m}_vs_linear"] for m in ("lstm", "mlp")}
            m = min(st, key=lambda k: st[k][0])
            mu, lo, hi, _ = st[m]
            fc = (f"**{m.upper()}** {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]" if hi < 0 else
                  f"AR-X ({m.upper()} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}])" if lo > 0 else
                  f"≈ ({m.upper()} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}])")
            lin = np.array(T["linear"]["mae_h"])
            net = np.minimum(*[np.mean([T[f"{k}/{s}"]["mae_h"] for s in S], 0) for k in ("lstm", "mlp")])
            hs = [h + 1 for h in range(len(lin)) if net[h] < lin[h]]
            cells = []
            for i, e in enumerate(map(str, LH["eps"])):
                txt, w = dps_verdict(D, e, mode, S)
                count[i][w] += 1
                cells.append(txt)
            et = " / ".join(eps_txt(LH, v, e) for e in LH["eps"])
            md.append(f"| {ds} ({TRAIN_H.get(ds, '?')}) | {NAMES[v]} [{UNITS[v]}] | {et} | {fc} | {h_ranges(hs)} | " +
                      " | ".join(cells) + " |")
    md.append("")
    md.append("Summary over all dataset × target pairs (network / tie / AR-X): " + "; ".join(
        f"ε {eps_head(L0, eps[i])}: {c['net']} / {c['tie']} / {c['arx']}" for i, c in count.items()) + "\n")


def main():
    LH, B = load("long_horizon.json"), load("esp32_bench.json")
    LJ, LN = load("jena/long_horizon.json"), load("nrel/long_horizon.json")
    md = ["# Results tables (generated by make_tables.py)\n"]
    if LH:
        t_forecast(LH, md)
        t_dps(LH, md)
        t_node(LH, md)
    t_esp32(B, load("size.json"), load("comp.json"), md)
    t_energy(load("energy_reference.json"), md, LH)
    if LJ:
        md.append("## Second dataset: Jena Climate 2009–2016 (hourly means, no GHI)\n")
        t_forecast(LJ, md, "-J")
        t_dps(LJ, md, "-J")
        t_node(LJ, md, "-J")
    if LN:
        md.append("## Third dataset: NREL SRRL BMS, Golden CO, 2019–2022 (hourly means, semi-arid, 1829 m)\n")
        t_forecast(LN, md, "-N")
        t_dps(LN, md, "-N")
        t_node(LN, md, "-N")
    sets = {k: v for k, v in (("SOLETE", LH), ("Jena", LJ), ("NREL", LN)) if v}
    if len(sets) >= 2:
        modes = [m for m in ("anchored", "rebase") if all(m in base_modes(x) for x in sets.values())]
        for i, mode in enumerate(modes):
            t_datasets(sets, md, mode, str(i + 1) if len(modes) > 1 else "")
    if sets:
        modes = [m for m in ("anchored", "rebase") if all(m in base_modes(x) for x in sets.values())]
        for i, mode in enumerate(modes):
            t_vs_arx(sets, md, mode, str(i + 1) if len(modes) > 1 else "")
    p = OUT / "chapter_tables.md"
    p.write_text("\n".join(md), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
