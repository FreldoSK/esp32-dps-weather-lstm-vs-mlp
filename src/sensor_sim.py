"""Python stand-in for the ESP32 sensor node: replays the SOLETE TEST split through the same int8 LSTM
DPS logic as firmware/main/main.cc and publishes over MQTT (or only counts transmissions with --offline).

  .venv\\Scripts\\python src\\sensor_sim.py --offline                 # tx % per variable, no network
  .venv\\Scripts\\python src\\sensor_sim.py --hour-ms 50              # live, broker on localhost
"""
import argparse
import json
import time

import numpy as np

import dps_live as dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vars", nargs="+", default=list(dl.VARS), choices=list(dl.VARS))
    ap.add_argument("--eps", type=float, default=0.10, help="DPS threshold as fraction of the range")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--node", default="sim")
    ap.add_argument("--hour-ms", type=int, default=100, help="replay speed: wall-clock ms per data hour")
    ap.add_argument("--sync", type=int, default=24, help="buffer CRC every N hours (0 = off)")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--backend", default="tflm", choices=["tflm", "tflite"],
                    help="tflm = numpy port of TFLite Micro (bit-exact with the ESP32); tflite = desktop interpreter")
    args = ap.parse_args()

    nodes = {v: dl.Node(v, eps=args.eps, backend=args.backend) for v in args.vars}
    sens = {v: dl.Sensor(nd, args.eps) for v, nd in nodes.items()}
    n = min(nd.n for nd in nodes.values())
    t0 = next(iter(nodes.values())).t0

    cli = None
    if not args.offline:
        import paho.mqtt.client as mqtt
        cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dps-{args.node}")
        cli.connect(args.broker, args.port)
        cli.loop_start()
        pub = lambda topic, msg: cli.publish(f"dps/{args.node}/{topic}", json.dumps(msg), qos=1).wait_for_publish()
        pub("start", {"t0": int(t0), "n": int(n), "eps": args.eps, "hour_ms": args.hour_ms, "vars": args.vars,
                      "seeds": {v: nd.seed for v, nd in nodes.items()}})

    tx = {v: 0 for v in nodes}
    t_start = time.time()
    for k in range(n):
        for v, s in sens.items():
            send, y, q = s.step(k)
            if send and k >= dl.L:
                tx[v] += 1
            if cli and send:
                pub(f"{v}/tx", {"t": int(t0 + k), "y": round(y, 5), "q": q})
            if cli and args.sync and k >= dl.L - 1 and (k + 1) % args.sync == 0:
                pub(f"{v}/sync", {"t": int(t0 + k), "crc": dl.crc(s.buf, k)})
        if cli:
            time.sleep(max(0.0, t_start + (k + 1) * args.hour_ms / 1000 - time.time()))
    if cli:
        pub("end", {"t": int(t0 + n - 1)})
        cli.loop_stop()

    m = n - dl.L
    print(f"TEST hours = {m}, eps = {args.eps:.0%}")
    for v, nd in nodes.items():
        print(f"{v:<5} seed={nd.seed} tx={tx[v]:>4} ({100 * tx[v] / m:.1f} %)  ops={','.join(nd.ops)}")


if __name__ == "__main__":
    main()
