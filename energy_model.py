"""Energy model for DPS on the ESP32-S3: does the on-sensor inference pay for the saved transmissions?

All currents are datasheet values (see DS below); the only measured quantity is the int8 LSTM inference time
on the ESP32-S3 (240 MHz, ESP-NN). Durations that no datasheet gives (Wi-Fi association + DHCP + MQTT,
BLE stack start-up) are explicit assumptions with a low / high range (see ASSUME).

Per hour and per variable, the sensor wakes from deep sleep and measures in every scheme; that part is the
same everywhere and is left out. What differs:
    periodic (no DPS):  E = E_tx                         (send every hour)
    DPS, model m:       E = E_inf(m) + p_m * E_tx        (p_m = fraction of hours transmitted)
    DPS, persistence:   E = p_pers * E_tx                (prediction = last value, no inference)
-> DPS with model m beats periodic sending if p_m < 1 - E_inf/E_tx,
   and beats persistence-DPS if p_pers - p_m > E_inf/E_tx.

  .venv\\Scripts\\python energy_model.py            # per-variable tables (results.json, 5 seeds) + node scenario
  .venv\\Scripts\\python energy_model.py --no-node  # skip the node scenario (runs the int8 LSTM replay, ~5 min)
"""
import argparse
import json
import math

import numpy as np

import compare_models as cm

# ------------------------------------------------------------------ datasheet values
DS = {
    "esp32s3": "Espressif, ESP32-S3 Series Datasheet v2.2 (2026-03-05), Sec. 5.6, Tables 5-7..5-10, 3.3 V, 25 C",
    "sx1262": "Semtech, SX1261/2 Data Sheet DS.SX1261-2.W.APP Rev. 1.2 (June 2019), Tables 3-5, 3-6, Sec. 6.1.4",
}
V = 3.3                       # [V] supply (ESP32-S3 measurement condition; SX1262 Table 3-6 at VBAT = 3.3 V)
I_WIFI_TX = 340e-3            # [A] 802.11b 1 Mbps @21 dBm, peak, 100 % duty           (ESP32-S3 Table 5-7)
I_WIFI_RX = 88e-3             # [A] 802.11b/g/n HT20 RX                                 (ESP32-S3 Table 5-7)
I_BLE_TX = 176e-3             # [A] Bluetooth LE TX @0 dBm                              (ESP32-S3 Table 5-8)
I_CPU_INF = 87.9e-3           # [A] Modem-sleep 240 MHz, single core 128-bit data access, all peripheral
                              #     clocks on (Typ2; Typ1 = 72.4 mA)                     (ESP32-S3 Table 5-9)
I_CPU_STACK = 54.6e-3         # [A] Modem-sleep 160 MHz, single core 32-bit, Typ2      (ESP32-S3 Table 5-9)
I_LIGHT = 240e-6              # [A] Light-sleep                                         (ESP32-S3 Table 5-10)
I_DEEP = 7e-6                 # [A] Deep-sleep, RTC memory on (holds the DPS buffer)    (ESP32-S3 Table 5-10)
I_LORA_TX = 45e-3             # [A] SX1262 +14 dBm, 868/915 MHz, optimal settings      (SX1262 Table 3-6)
I_LORA_RX = 4.6e-3            # [A] SX1262 RX LoRa 125 kHz, DC-DC                      (SX1262 Table 3-5)

# ------------------------------------------------------------------ measured on the ESP32-S3
T_INF_LSTM = 11.0e-3          # [s] int8 LSTM, 240 MHz, ESP-NN: 10.9..11.3 ms mean per variable (live run)
MACS = {"lstm": 114432, "mlp": 13312}
T_INF = {"lstm": T_INF_LSTM,  # MLP is not in the firmware -> estimate scaled by MACs (marked in the output)
         "mlp": T_INF_LSTM * MACS["mlp"] / MACS["lstm"]}

# ------------------------------------------------------------------ assumptions (not in any datasheet)
ASSUME = {
    # Wi-Fi from deep sleep: scan/auth/assoc + DHCP + TCP + MQTT CONNECT/PUBLISH (QoS 1) to a LAN broker.
    # The ESP32-S3 log of the live run shows auth -> IP in 1.16 s (WPA2, DHCP); MQTT adds round trips.
    "wifi_t_conn": (1.5, 0.5, 3.0),     # [s] base, low (static IP + stored channel/BSSID), high
    "wifi_tx_duty": 0.05,               # fraction of the connection time the PA is on (rest = RX)
    # BLE: non-connectable advertising (no pairing), controller + host start-up after deep sleep
    "ble_t_stack": (0.10, 0.03, 0.30),  # [s] CPU at 160 MHz while the BLE stack starts
    "ble_events": 3,                    # advertising events per message (unacknowledged -> repeat)
    "ble_ifs": 150e-6,                  # [s] radio turnaround per channel
    # LoRaWAN class A, EU868: uplink at SF, RX1 after 1 s (same SF), RX2 after 2 s (SF12), MCU in light sleep
    "lora_sf": (7, 12),
    "lora_rx_symbols": 6,               # minimum RX window to detect a preamble
}
PAYLOAD_VAR = 4                         # [B] app payload for one variable: var id, hour counter (2 B), int8 q
LORAWAN_OVH = 13                        # [B] MHDR 1 + DevAddr 4 + FCtrl 1 + FCnt 2 + FPort 1 + MIC 4


def lora_toa(pl, sf, bw=125e3, cr=1, preamble=8, crc=True, explicit=True):
    """Time on air [s], SX1261/2 datasheet Sec. 6.1.4 (SF7..SF12; LDRO for symbol time >= 16 ms)."""
    ts = 2 ** sf / bw
    ldro = ts >= 16e-3
    num = 8 * pl + (16 if crc else 0) - 4 * sf + (20 if explicit else 0)
    den = 4 * (sf - 2) if ldro else 4 * sf
    n_sym = preamble + 4.25 + 8 + math.ceil(max(num, 0) / den) * (cr + 4)
    return n_sym * ts


def e_wifi(t_conn):
    d = ASSUME["wifi_tx_duty"]
    return V * t_conn * ((1 - d) * I_WIFI_RX + d * I_WIFI_TX)


def e_ble(t_stack, pl):
    bits = 8 * (1 + 4 + 2 + 6 + 2 + pl + 3)           # LE 1M: preamble, AA, header, AdvA, AD header, data, CRC
    t_radio = ASSUME["ble_events"] * 3 * (bits * 1e-6 + ASSUME["ble_ifs"])
    return V * (t_stack * I_CPU_STACK + t_radio * I_BLE_TX)


def e_lora(sf, pl):
    toa = lora_toa(pl + LORAWAN_OVH, sf)
    n = ASSUME["lora_rx_symbols"]
    rx = n * 2 ** sf / 125e3 + n * 2 ** 12 / 125e3     # RX1 (uplink SF) + RX2 (SF12)
    mcu = (2.0 + toa) * I_LIGHT                         # ESP32 light sleep during ToA and the RX delays
    return V * (toa * I_LORA_TX + rx * I_LORA_RX + mcu)


def radios(pl):
    """{name: (E_tx base, low, high)} [J] for one message with pl bytes of app payload."""
    w, b = ASSUME["wifi_t_conn"], ASSUME["ble_t_stack"]
    r = {"Wi-Fi": tuple(e_wifi(t) for t in w), "BLE": tuple(e_ble(t, pl) for t in b)}
    for sf in ASSUME["lora_sf"]:
        e = e_lora(sf, pl)
        r[f"LoRa SF{sf}"] = (e, e, e)
    return r


def e_inf(model):
    return V * I_CPU_INF * T_INF[model] if model in T_INF else 0.0


# ------------------------------------------------------------------ per-variable tables (results.json)
def load_tx(seeds):
    """{var: {eps: {scheme: (mean, std) of test tx fraction over seeds}}}."""
    cm.set_clock(True)
    out = {}
    for col in cm.TARGETS:
        R = [json.loads((cm.out_dir(col, s) / "results.json").read_text()) for s in seeds]
        out[col] = {}
        for e in cm.EPS_LIST:
            tx = lambda r, m, v: r[m][v]["test"]["dps"][str(e)][0] / 100
            rows = {"persistence": [tx(r, "persistence", "torch") for r in R],
                    "best baseline": [min(tx(r, b, "torch") for b in cm.BASELINES) for r in R],
                    "mlp": [tx(r, "mlp", "i8") for r in R],
                    "lstm": [tx(r, "lstm", "i8") for r in R]}
            out[col][e] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}
    return out


def per_variable(tx, R):
    print("\n=== Per variable: energy per hour [mJ] = E_inf + tx * E_tx (TEST, int8, mean over seeds) ===")
    print("    'best baseline' = lowest tx of persistence / seasonal24 / climatology per seed (no inference)")
    res = {}
    for col, by_eps in tx.items():
        res[col] = {}
        for e, rows in by_eps.items():
            print(f"\n{col}  eps = {e:.0%}")
            print(f"{'scheme':<15}{'tx %':>12}" + "".join(f"{r:>12}" for r in R))
            res[col][str(e)] = {}
            for k, (mu, sd) in rows.items():
                E = {r: 1e3 * (e_inf(k) + mu * R[r][0]) for r in R}
                res[col][str(e)][k] = {"tx": mu, "tx_std": sd, "mJ_per_h": E}
                print(f"{k:<15}{100 * mu:>7.1f}+-{100 * sd:<3.1f}" + "".join(f"{E[r]:>12.2f}" for r in R))
            print(f"{'periodic':<15}{100.0:>7.1f}     " + "".join(f"{1e3 * R[r][0]:>12.2f}" for r in R))
    return res


def verdict(tx, R):
    """LSTM vs persistence and vs best baseline: who wins in energy, per radio (base assumptions)."""
    print("\n=== LSTM int8 vs zero-inference baselines in energy (base assumptions) ===")
    print("    '+' = LSTM uses less energy, '-' = baseline uses less; columns eps 2/5/10 %")
    print(f"{'variable':<20}{'vs':<15}" + "".join(f"{r:>14}" for r in R))
    out = {}
    for col, by_eps in tx.items():
        for ref in ("persistence", "best baseline"):
            cells = []
            for r in R:
                s = ""
                for e in cm.EPS_LIST:
                    rows = by_eps[e]
                    d = (rows[ref][0] - rows["lstm"][0]) * R[r][0] - e_inf("lstm")
                    s += "+" if d > 0 else "-"
                    out.setdefault(col, {}).setdefault(ref, {}).setdefault(r, []).append(d > 0)
                cells.append(s)
            print(f"{col:<20}{ref:<15}" + "".join(f"{c:>14}" for c in cells))
    return out


# ------------------------------------------------------------------ node scenario (replay, deployed models)
def node_masks(eps):
    """Per-hour transmit masks for the deployed int8 LSTM (bit-exact with the ESP32) and for persistence
    on the same replay hours. -> (lstm [5, n], persistence [5, n]) bool, test hours only."""
    import dps_live as dl
    L, P = [], []
    for v in dl.VARS:
        nd = dl.Node(v, eps=eps)
        s = dl.Sensor(nd, eps)
        m = np.array([s.step(k)[0] for k in range(nd.n)])[dl.L:]
        y = nd.y.astype(np.float64)
        rec, p = y[dl.L - 1], []
        for k in range(dl.L, nd.n):
            send = abs(y[k] - rec) > eps * float(nd.scale)
            rec = y[k] if send else rec
            p.append(send)
        L.append(m)
        P.append(np.array(p))
    n = min(map(len, L))
    return np.stack([a[:n] for a in L]), np.stack([a[:n] for a in P])


def node(eps_list):
    """One node measures all 5 variables and sends one packet per hour with the values that need sending.
    Energy per hour = 5 inferences (LSTM) + P(any variable transmits) * E_tx(payload of that hour)."""
    print("\n=== Node with 5 variables (one packet per hour; replay of the TEST split, deployed int8 LSTM) ===")
    print(f"    deep-sleep floor (ESP32-S3 only, {I_DEEP * 1e6:.0f} uA) = {1e3 * V * I_DEEP * 3600:.1f} mJ/h, "
          "not included below")
    out = {}
    for eps in eps_list:
        ml, mp = node_masks(eps)
        n = ml.shape[1]
        print(f"\neps = {eps:.0%}, {n} h   hours with a packet: LSTM {100 * ml.any(0).mean():.1f} %, "
              f"persistence {100 * mp.any(0).mean():.1f} %   (single variables LSTM: "
              + ", ".join(f"{100 * x:.1f}" for x in ml.mean(1)) + " %)")
        R0 = radios(2 + 1 + 5)                         # periodic: hour counter, bitmask, 5 values
        print(f"{'scheme':<14}{'packets %':>10}" + "".join(f"{r:>12}" for r in R0) + "   [mJ/h]")
        out[str(eps)] = {}
        for name, m, inf in (("periodic", np.ones_like(ml), 0.0), ("persistence", mp, 0.0),
                             ("LSTM", ml, 5 * e_inf("lstm"))):
            E = {}
            for r in R0:
                tot = 0.0
                for h in range(n):
                    k = int(m[:, h].sum())
                    if k:
                        tot += radios(2 + 1 + k)[r][0]
                E[r] = 1e3 * (inf + tot / n)
            out[str(eps)][name] = {"packets": float(m.any(0).mean()), "mJ_per_h": E}
            print(f"{name:<14}{100 * m.any(0).mean():>9.1f} " + "".join(f"{E[r]:>12.2f}" for r in R0))
    return out


# ------------------------------------------------------------------ reference node (Wi-Fi + MQTT, anchored DPS)
# Sensors of the reference node; datasheet values (typ), V = 3.3 V.
DS_SENS = {
    "sht40": "Sensirion, SHT4x Datasheet Version 7.3 (June 2026), Table 4 and Sec. 3.1",
    "lps22hb": "STMicroelectronics, LPS22HB Datasheet DocID027083 Rev 4 (Dec. 2015), Table 4",
    "bh1750": "ROHM, BH1750FVI Datasheet Rev.D (2011.11), electrical characteristics and MTreg section",
}
SENS = {
    # SHT40: high repeatability, 320 uA typ (500 max) for 6.9 ms typ (8.3 max); idle 0.08 uA
    "sht40": {"i": 320e-6, "t": 6.9e-3, "i_idle": 0.08e-6},
    # LPS22HB one-shot: charge per conversion from the 1 Hz figure (12 uA low-noise) minus power-down (1 uA)
    "lps22hb": {"q": (12e-6 - 1e-6) * 1.0, "i_idle": 1e-6},
    # BH1750: one-time H-resolution with MTreg = 31 (minimum) for the 100 klx range needed in sunlight:
    # 120 ms x 31/69 = 54 ms typ; 120 uA typ (190 max); power-down 0.01 uA
    "bh1750": {"i": 120e-6, "t": 120e-3 * 31 / 69, "i_idle": 0.01e-6},
}
ASSUME_NODE = {
    "boot_current": I_CPU_STACK,   # [A] ROM + 2nd-stage bootloader + app start after deep sleep (CPU, no radio)
    "boot_s_default": 0.30,        # [s] used only if the on-chip wake-up measurement is missing
}


def bench():
    """On-chip measurements (bench_capture.py -> out/esp32_bench.json) or None."""
    p = cm.OUT / "esp32_bench.json"
    return json.loads(p.read_text()) if p.exists() else None


def measured(B):
    """-> measured times [s] used by the reference node model (None where not measured)."""
    m = {"inf": {}, "init": {}, "boot": None, "silent_work": None, "replan_work": None, "wifi_msg": None,
         "wifi_msg_all": []}
    if not B:
        return m
    for r in B:
        if r["type"] == "latency":
            m["inf"].setdefault(r["kind"], []).append(r["mean_us"] * 1e-6)
        if r["type"] == "model":
            m["init"].setdefault(r["kind"], []).append(r["init_us_mean"] * 1e-6)
        if r["type"] == "wake":
            S, Rp = r["silent"], r["replan"]
            boot = [x for x in r["boot_us"] if x > 0]
            m["boot"] = float(np.median(boot)) * 1e-6 if boot else None
            m["silent_work"] = float(np.median(r["work_us"][:S])) * 1e-6
            m["replan_work"] = float(np.median(r["work_us"][S:S + Rp])) * 1e-6
            pub = [x for x in r["mqtt_puback_us"][S + Rp:] if x > 0]
            m["wifi_msg"] = float(np.median(pub)) * 1e-6 if pub else None
            m["wifi_msg_all"] = [x * 1e-6 for x in pub]
    m["inf"] = {k: float(np.mean(v)) for k, v in m["inf"].items()}
    m["init"] = {k: float(np.mean(v)) for k, v in m["init"].items()}
    return m


def e_sense():
    """One measurement of all reference sensors incl. the MCU waiting in light sleep [J]."""
    s = SENS
    e = V * (s["sht40"]["i"] * s["sht40"]["t"] + s["lps22hb"]["q"] + s["bh1750"]["i"] * s["bh1750"]["t"])
    t_wait = max(s["sht40"]["t"], s["bh1750"]["t"])          # triggered together, ESP32 in light sleep meanwhile
    return e + V * I_LIGHT * t_wait


def reference_node():
    """Reference node: ESP32-S3 module + SHT40 + LPS22HB + BH1750 (temperature, humidity, pressure, GHI proxy),
    Wi-Fi + MQTT. Per hour: deep sleep -> wake -> measure -> DPS decision -> [inference] -> [one MQTT message]
    -> deep sleep. Packet / inference counts from long_horizon.json (TEST replay, bit-exact int8 models,
    reproduced on the ESP32-S3 by the benchmark); times measured on the chip where available."""
    p = cm.OUT / "long_horizon.json"
    if not p.exists():
        print("\n(reference node skipped: run long_horizon.py first)")
        return None
    node = json.loads(p.read_text())["node"]["node4"]
    M = measured(bench())
    t_inf = {k: M["inf"].get(k, T_INF.get(k)) for k in ("lstm", "mlp")}
    t_init = {k: M["init"].get(k, 0.0) for k in ("lstm", "mlp")}
    e_var = {k: V * I_CPU_INF * (t_inf[k] + t_init[k]) for k in t_inf}         # per variable and inference event
    boot = M["boot"] if M["boot"] is not None else ASSUME_NODE["boot_s_default"]
    E_wake = V * ASSUME_NODE["boot_current"] * boot
    E_sense = e_sense()
    E_floor = V * 3600 * (I_DEEP + sum(s["i_idle"] for s in SENS.values()))
    d = ASSUME["wifi_tx_duty"]
    if M["wifi_msg"] is not None:
        t_msg = M["wifi_msg"]
        wifi_src = f"measured on the ESP32-S3: {1e3 * t_msg:.0f} ms (median) from Wi-Fi init to MQTT PUBACK"
    else:
        t_msg = ASSUME["wifi_t_conn"][0]
        wifi_src = f"ASSUMED {t_msg} s (no on-chip measurement)"
    E_msg = V * t_msg * ((1 - d) * I_WIFI_RX + d * I_WIFI_TX)

    print("\n=== Reference node (ESP32-S3 + SHT40 + LPS22HB + BH1750, Wi-Fi + MQTT), 4 variables, TEST replay ===")
    print("Sources: " + "; ".join(DS_SENS.values()))
    print(f"wake-up from deep sleep {1e3 * boot:.0f} ms ({'measured' if M['boot'] is not None else 'ASSUMED'}) "
          f"x {1e3 * ASSUME_NODE['boot_current']:.1f} mA = {1e3 * E_wake:.2f} mJ")
    print(f"measurement (SHT40 + LPS22HB + BH1750 MTreg 31, MCU in light sleep) = {1e3 * E_sense:.3f} mJ")
    print(f"deep-sleep floor (ESP32-S3 + sensor idle currents) = {1e3 * E_floor:.1f} mJ/h")
    for k in e_var:
        print(f"inference event {k}: init {1e3 * t_init[k]:.2f} ms + invoke {1e3 * t_inf[k]:.2f} ms "
              f"({'measured' if k in M['inf'] else 'ESTIMATE'}) = {1e3 * e_var[k]:.3f} mJ per variable")
    print(f"MQTT message over Wi-Fi from deep sleep = {1e3 * E_msg:.1f} mJ ({wifi_src})")

    out = {"sources": DS_SENS, "sensors": SENS, "assume": ASSUME_NODE, "measured": M, "E_wake": E_wake,
           "E_sense": E_sense, "E_floor_h": E_floor, "E_inf_event": e_var, "E_msg": E_msg, "t_msg": t_msg,
           "wifi_source": wifi_src, "rows": {}}
    print(f"\n{'eps':<5}{'scheme':<26}{'msgs %':>8}{'inf/h':>7}{'mJ/h':>10}{'vs periodic':>13}{'vs persist.':>13}")
    for e, by_m in node.items():
        rows = {"periodic": (1.0, 0.0, None)}
        for m, by_mode in by_m.items():
            for mode, x in by_mode.items():
                rows[f"{m} {mode}"] = (x["packets"], x["inf_per_h"], m if m in e_var else None)
        E = {k: E_floor + E_wake + E_sense + (inf * e_var[kind] if kind else 0.0) + pk * E_msg
             for k, (pk, inf, kind) in rows.items()}
        out["rows"][e] = {}
        for k, (pk, inf, kind) in rows.items():
            sp, ss = 1 - E[k] / E["periodic"], 1 - E[k] / E["persistence independent"]
            out["rows"][e][k] = {"messages": pk, "inf_per_h": inf, "mJ_per_h": 1e3 * E[k],
                                 "saving_vs_periodic": sp, "saving_vs_persistence": ss}
            print(f"{float(e):<5.0%}{k:<26}{100 * pk:>8.1f}{inf:>7.2f}{1e3 * E[k]:>10.1f}{100 * sp:>12.1f}%"
                  f"{100 * ss:>12.1f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-node", action="store_true")
    ap.add_argument("--reference-only", action="store_true", help="only the reference node (Wi-Fi + MQTT)")
    args = ap.parse_args()
    if args.reference_only:
        r = reference_node()
        p = cm.OUT / "energy_reference.json"
        p.write_text(json.dumps(r, indent=1))
        print(f"\n-> {p}")
        return

    R = radios(PAYLOAD_VAR)
    print("Sources:\n  " + "\n  ".join(DS.values()))
    print(f"\n=== Energy per event (V = {V} V) ===")
    for m in T_INF:
        note = "measured on ESP32-S3" if m == "lstm" else "ESTIMATE (scaled by MACs, not in firmware)"
        print(f"inference {m:<5} {1e3 * T_INF[m]:6.2f} ms x {1e3 * I_CPU_INF:.1f} mA = {1e3 * e_inf(m):6.3f} mJ  ({note})")
    for sf in ASSUME["lora_sf"]:
        print(f"LoRa SF{sf} time on air ({PAYLOAD_VAR}+{LORAWAN_OVH} B) = "
              f"{1e3 * lora_toa(PAYLOAD_VAR + LORAWAN_OVH, sf):.1f} ms")
    print(f"\n{'radio':<11}{'E_tx mJ':>10}{'range':>18}{'break-even tx % vs periodic':>30}"
          f"{'min. tx drop vs persistence':>30}")
    for r, (e, lo, hi) in R.items():
        be = 100 * (1 - e_inf("lstm") / e)
        dp = 100 * e_inf("lstm") / np.array([e, hi, lo])
        print(f"{r:<11}{1e3 * e:>10.2f}{f'{1e3 * lo:.1f}..{1e3 * hi:.1f}':>18}{be:>29.1f}%"
              f"{f'{dp[0]:.2f} pp ({dp[1]:.2f}..{dp[2]:.2f})':>30}")

    tx = load_tx(args.seeds)
    res = {"sources": DS, "assumptions": ASSUME, "V": V, "t_inf_s": T_INF, "e_inf_J": {m: e_inf(m) for m in T_INF},
           "e_tx_J": R, "per_variable": per_variable(tx, R), "lstm_wins": verdict(tx, R)}
    if not args.no_node:
        res["node"] = node(cm.EPS_LIST)
    res["reference_node"] = reference_node()
    p = cm.OUT / "energy.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
