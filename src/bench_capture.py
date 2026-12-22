"""Capture the on-device benchmark (firmware with CONFIG_DPS_BENCH=y) from the serial console.

Resets the chip, records every console line to out/esp32_bench.log and the "BENCH {json}" records to
out/esp32_bench.json. Survives the USB re-enumeration on every deep sleep (the port is reopened).
Needs pyserial (the ESP-IDF Python has it):

  C:\\Espressif\\tools\\python\\v6.0.2\\venv\\Scripts\\python.exe src\\bench_capture.py --port COM36
"""
import argparse
import json
import time
from pathlib import Path

import serial

OUT = Path(__file__).resolve().parents[1] / "out"


def open_port(port, reset=False):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 1
    s.dtr = False
    s.rts = False
    s.open()
    if reset:                      # EN pulse (USB-Serial-JTAG / auto-reset circuit), normal boot (IO0 high)
        for state in (True, False):
            s.rts = state
            s.dtr = s.dtr          # usbser.sys (Windows) sends the line state only on a DTR write (as esptool)
            time.sleep(0.1)
        s.close()                  # the chip resets -> USB re-enumerates
        raise serial.SerialException("reset")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM36")
    ap.add_argument("--timeout", type=float, default=3600, help="give up after this many seconds")
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--out", default="esp32_bench", help="output name in out/ (.json + .log); use another name "
                    "for extra measurements so the main benchmark is not overwritten")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    log = open(OUT / f"{args.out}.log", "w", encoding="utf-8")
    recs, t0, s = [], time.time(), None
    reset = not args.no_reset
    while time.time() - t0 < args.timeout:
        try:
            if s is None:
                do_reset, reset = reset, False
                s = open_port(args.port, do_reset)
            raw = s.readline()
        except (serial.SerialException, OSError):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
            s = None
            time.sleep(0.3)        # port gone (deep sleep) -> wait for re-enumeration
            continue
        if not raw:
            continue
        line = raw.decode("utf-8", "replace").rstrip()
        log.write(f"{time.time() - t0:9.2f} {line}\n")
        log.flush()
        i = line.find("BENCH {")
        if i < 0:
            continue
        try:
            r = json.loads(line[i + 6:])
        except json.JSONDecodeError:
            continue
        if r["type"] == "wake" and any(x.get("type") == "wake" for x in recs):
            continue               # printed 3x
        recs.append(r)
        if r["type"] in ("dps", "node"):
            print(f"{r['type']:<5}{r.get('var', r.get('node')):<6}{r['kind']:<5}{r['eps_pct']:>3}% {r['mode']:<12}"
                  f"match={r['match']}", flush=True)
        else:
            print(line[i:], flush=True)
        (OUT / f"{args.out}.json").write_text(json.dumps(recs, indent=1))
        if r["type"] == "done":
            break
    print(f"{len(recs)} records -> {OUT / (args.out + '.json')}")


if __name__ == "__main__":
    main()
