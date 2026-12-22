"""Reference-node table of the book chapter (Table 7) from the on-chip benchmark with all three models.

Message and inference counts come from out/esp32_bench_cnn.json (node4 runs on the ESP32-S3, 126 runs, all
bit-exact with the offline replay). Latency and interpreter init are taken from the same benchmark. The other
energies (deep-sleep floor, wake-up, measurement, one Wi-Fi/MQTT message) and the send-on-delta rows come from
out/energy_reference.json (energy_model.py); send-on-delta does not depend on the network seeds.

  .venv\\Scripts\\python src\\node_energy_bench.py      -> prints the table, writes out/node_energy_bench.json
"""
import json
import statistics as st
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out"
V = 3.3


def main():
    R = json.loads((OUT / "energy_reference.json").read_text())
    B = json.loads((OUT / "esp32_bench_cnn.json").read_text())
    m = R["measured"]
    # CPU current during inference, as used by energy_model.py (recovered from its LSTM event energy)
    i_cpu = R["E_inf_event"]["lstm"] / (V * (m["inf"]["lstm"] + m["init"]["lstm"]))
    lat, init = {}, {}
    for k in ("mlp", "lstm", "cnn_lstm"):
        L = [r for r in B if r["type"] == "latency" and r["kind"] == k]
        lat[k] = sum(r["mean_us"] * r["n"] for r in L) / sum(r["n"] for r in L) * 1e-6
        init[k] = st.mean(r["init_us_mean"] for r in B if r["type"] == "model" and r["kind"] == k) * 1e-6
    e_inf = {k: V * i_cpu * lat[k] for k in lat}                       # one forecast
    e_event = {k: V * i_cpu * (lat[k] + init[k]) for k in lat}         # interpreter init + forecast
    base = R["E_floor_h"] + R["E_wake"] + R["E_sense"]
    e_msg = R["E_msg"]
    out = {"i_cpu": i_cpu, "latency_s": lat, "init_s": init, "E_inf_mJ": {k: 1e3 * v for k, v in e_inf.items()},
           "E_event_mJ": {k: 1e3 * v for k, v in e_event.items()}, "E_msg_mJ": 1e3 * e_msg, "rows": {}}
    print("event energy [mJ]: " + ", ".join(f"{k} {1e3 * v:.2f}" for k, v in e_event.items())
          + f"; message {1e3 * e_msg:.1f} mJ = {e_msg / e_event['lstm']:.0f} LSTM events")
    periodic = 1e3 * (base + e_msg)
    for e in (2, 5, 10):
        key = f"0.0{e}" if e < 10 else "0.1"
        sod = R["rows"][key]["persistence independent"]
        rows = {"periodic": (1.0, 0.0, periodic),
                "send-on-delta": (sod["messages"], 0.0, sod["mJ_per_h"])}
        for r in B:
            if r["type"] == "node" and r["node"] == "node4" and r["eps_pct"] == e:
                rho, nu = r["packets"] / r["hours"], r["inf"] / r["hours"]
                rows[f"{r['kind']} {r['mode']}"] = (rho, nu, 1e3 * (base + rho * e_msg + nu * e_event[r["kind"]]))
        print(f"\neps = {e} %")
        print(f"{'scheme':<22}{'msg %':>7}{'red. %':>8}{'inf/h':>7}{'mJ/h':>8}{'vs per.':>9}{'vs SoD':>8}")
        out["rows"][e] = {}
        for k, (rho, nu, E) in rows.items():
            vp, vs = 1 - E / periodic, 1 - E / sod["mJ_per_h"]
            out["rows"][e][k] = {"messages": rho, "inf_per_h": nu, "mJ_per_h": E,
                                 "saving_vs_periodic": vp, "saving_vs_sod": vs}
            print(f"{k:<22}{100 * rho:>7.1f}{100 * (1 - rho):>8.1f}{nu:>7.2f}{E:>8.1f}{100 * vp:>8.1f}%{100 * vs:>7.1f}%")
    (OUT / "node_energy_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
