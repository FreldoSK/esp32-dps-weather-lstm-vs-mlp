"""DPS server (sink): subscribes to the sensor's MQTT messages, runs the same int8 LSTM models and
reconstructs every hour of every variable. Hours without a message = the shared prediction.

Topics (node = sensor id):
  dps/<node>/start        {"t0", "n", "eps", "hour_ms", "vars", ...}   -> reset state
  dps/<node>/<var>/tx     {"t", "y", "q"}   measurement (|y - prediction| > eps or warm-up)
  dps/<node>/<var>/sync   {"t", "crc"}      CRC-32 of the sensor's last 24 buffer entries
  dps/<node>/end          {"t"}             replay finished -> report

Because this is a replay of SOLETE, the server also knows the true values and checks that the
reconstruction error never exceeds eps (the DPS guarantee). Results go to SQLite (out/live.sqlite).

  .venv\\Scripts\\python src\\dps_server.py
"""
import argparse
import os
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

import dps_live as dl

DB = Path(__file__).resolve().parents[1] / "out" / "live.sqlite"


class VarState:
    def __init__(self, nd, eps):
        self.nd, self.eps = nd, eps
        self.buf = np.zeros(nd.n, np.int8)
        self.val = np.full(nd.n, np.nan)
        self.src = np.zeros(nd.n, np.int8)        # 1 = received, 0 = predicted
        self.done = -1                           # last replay hour already reconstructed
        self.tx = self.sync_ok = self.sync_bad = self.late = 0

    def advance(self, k):
        """Fill hours done+1 .. k that had no message with the shared prediction."""
        nd = self.nd
        for j in range(self.done + 1, min(k, nd.n - 1) + 1):
            if j < dl.L:
                raise RuntimeError(f"{nd.var}: warm-up hour {j} missing (lost message?)")
            qo = nd.predict(self.buf, j)
            self.buf[j] = nd.out2in[qo + 128]
            self.val[j] = nd.value(qo)
            self.src[j] = 0
        self.done = max(self.done, k)

    def receive(self, k, y, q):
        if k <= self.done:
            self.late += 1                       # hour already predicted -> buffers would diverge
        self.advance(k - 1)
        self.buf[k], self.val[k], self.src[k] = q, y, 1
        self.done = max(self.done, k)
        if k >= dl.L:
            self.tx += 1

    def report(self):
        nd, m = self.nd, slice(dl.L, self.done + 1)
        err = np.abs(self.val[m] - nd.y[m])
        hours = len(err)
        lim = self.eps * nd.scale
        return {"var": nd.var, "hours": hours, "tx": self.tx, "tx_pct": 100 * self.tx / max(hours, 1),
                "mae": float(err.mean()) if hours else np.nan, "max_err": float(err.max()) if hours else np.nan,
                "eps_abs": lim, "violations": int((err > lim + 1e-6).sum()), "unit": nd.d["unit"],
                "sync_ok": self.sync_ok, "sync_bad": self.sync_bad, "late": self.late}


class Server:
    def __init__(self, db):
        self.state, self.node, self.db = {}, None, db

    def on_message(self, topic, msg):
        parts = topic.split("/")                 # dps/<node>/<kind> or dps/<node>/<var>/<kind>
        node, kind = parts[1], parts[-1]
        if kind == "start":
            print(f"[{node}] start t0={msg['t0']} n={msg['n']} eps={msg['eps']:.0%} vars={msg['vars']}", flush=True)
            self.node, self.t0 = node, msg["t0"]
            seeds = msg.get("seeds", {})
            self.state = {v: VarState(dl.Node(v, seed=seeds.get(v), eps=msg["eps"]), msg["eps"]) for v in msg["vars"]}
            for v, s in self.state.items():
                if s.nd.t0 != self.t0:
                    raise RuntimeError(f"{v}: sensor t0={self.t0}, server t0={s.nd.t0} (different dataset split)")
            self.started = time.time()
            return
        if node != self.node:
            return
        if kind == "end":
            for s in self.state.values():
                s.advance(msg["t"] - self.t0)
            self.finish()
            return
        s = self.state.get(parts[2])
        if s is None:
            return
        if kind == "stats":                      # sensor-side numbers (ESP32: inference time, arena)
            print(f"[{node}] {parts[2]} sensor stats: {msg}", flush=True)
            return
        if kind == "selftest":                   # ESP32 golden-vector check against tflm_int8.py
            rp_bad = msg.get("rp_bad", 0)        # full replay trajectory check (newer firmware)
            ok = msg["bad_windows"] == 0 and rp_bad == 0
            print(f"[{node}] {parts[2]} self-test {'OK' if ok else 'FAILED'}: "
                  f"{msg['windows'] - msg['bad_windows']}/{msg['windows']} windows bit-exact"
                  + ("" if not msg["bad_windows"] else
                     f", {msg['bad_values']} values differ, first bad window {msg['first_bad']}")
                  + ("" if "rp_hours" not in msg else
                     f"; replay {msg['rp_hours'] - rp_bad}/{msg['rp_hours']} hours bit-exact"
                     + ("" if not rp_bad else f" (first bad hour {msg['rp_first']}: "
                                              f"ESP32 {msg['rp_got']}, tflm_int8.py {msg['rp_exp']})"))
                  + (f"; esp-nn {'on' if msg['esp_nn'] else 'off'}" if "esp_nn" in msg else ""),
                  flush=True)
            return
        k = msg["t"] - self.t0
        if kind == "tx":
            s.receive(k, msg["y"], msg["q"])
        elif kind == "sync":
            s.advance(k)
            ok = dl.crc(s.buf, k) == msg["crc"]
            s.sync_ok += ok
            s.sync_bad += not ok
            if not ok:
                print(f"[{node}] {parts[2]}: buffer CRC mismatch at t={msg['t']} -> server and sensor diverged", flush=True)
                if "buf" in msg:                     # diagnostics: sensor sent its buffer -> show differing hours
                    j0 = k - dl.L + 1
                    for i, q in enumerate(msg["buf"]):
                        j = j0 + i
                        if q != s.buf[j]:
                            print(f"    hour {j}: sensor {q} server {s.buf[j]} "
                                  f"({'received' if s.src[j] else 'predicted'} on server)", flush=True)
            if (k + 1) % (24 * 7) == 0:
                print(f"[{node}] {s.nd.ts[k]:%Y-%m-%d}  " + "  ".join(
                    f"{v}:{st.tx}" for v, st in self.state.items()), flush=True)

    def finish(self):
        print(f"\n[{self.node}] replay finished in {time.time() - self.started:.0f} s")
        print(f"{'var':<5}{'hours':>6}{'tx':>6}{'tx %':>7}{'MAE':>10}{'max err':>10}{'eps':>9}  viol  sync ok/bad  late")
        rows = []
        for v, s in self.state.items():
            r = s.report()
            print(f"{v:<5}{r['hours']:>6}{r['tx']:>6}{r['tx_pct']:>7.1f}{r['mae']:>10.3f}{r['max_err']:>10.3f}"
                  f"{r['eps_abs']:>9.3f}  {r['violations']:>4}  {r['sync_ok']:>4}/{r['sync_bad']:<4}  {r['late']:>4}  {r['unit']}")
            nd = s.nd
            k = np.arange(s.done + 1)
            rows += [(self.node, v, str(nd.ts[j]), float(nd.y[j]), float(s.val[j]), int(s.src[j])) for j in k]
        self.db.execute("DELETE FROM series WHERE node = ?", (self.node,))
        self.db.executemany("INSERT INTO series VALUES (?,?,?,?,?,?)", rows)
        self.db.commit()
        print(f"series -> {DB}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--node", default="+", help="only this sensor node id (default: any); use on a shared broker")
    args = ap.parse_args()

    import paho.mqtt.client as mqtt
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS series (node TEXT, var TEXT, time TEXT, y_true REAL, y_rec REAL, received INT)")
    srv = Server(db)

    def on_connect(cli, userdata, flags, rc, props=None):
        cli.subscribe(f"dps/{args.node}/#", qos=1)
        print(f"connected to {args.broker}:{args.port}, waiting for a sensor ...", flush=True)

    def on_message(cli, userdata, m):
        try:
            srv.on_message(m.topic, json.loads(m.payload))
        except Exception as e:                   # keep the server alive, but make the problem visible
            print(f"error on {m.topic}: {e!r}", flush=True)

    cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dps-server-{os.urandom(3).hex()}")   # unique on a shared broker
    cli.on_connect, cli.on_message = on_connect, on_message
    cli.connect(args.broker, args.port)
    cli.loop_forever()


if __name__ == "__main__":
    main()
