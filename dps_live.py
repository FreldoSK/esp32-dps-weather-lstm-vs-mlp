"""Live DPS (sensor <-> server) shared by dps_server.py, sensor_sim.py and export_firmware.py.

Replay of the SOLETE TEST split with the int8 LSTM (with clock) models from compare_models.py.

Bit-exactness between ESP32 and server: both sides keep the shared history buffer in the model's
int8 input domain (q = quantised z), not as floats. The .tflite models have float I/O with an internal
QUANTIZE / DEQUANTIZE op; we feed exactly representable values x = (q - zi) * si, so QUANTIZE gives q
back exactly, and recover the int8 output qo = round(y / so + zo) exactly from DEQUANTIZE. Every other
step (measurement -> q, prediction -> q, time features -> q) is a lookup table computed here once and
copied into the firmware, so no float rounding can make the two sides diverge.

The model itself runs through tflm_int8.py, a bit-exact numpy port of the TFLite Micro kernels: the
desktop TFLite interpreter has a different integer LSTM kernel and disagrees with the ESP32 on ~1/4 of
the predictions (backend="tflite" keeps it for comparison).
"""
import json
import os
import warnings
import zlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")

import numpy as np

import compare_models as cm
import tflm_int8

VARS = {"temp": "TEMPERATURE[degC]", "hum": "HUMIDITY[%]", "pres": "Pressure[mbar]",
        "wind": "WIND_SPEED[m1s]", "ghi": "GHI[kW1m2]"}
L = cm.L


def qround(x):
    """TFLite rounding (half away from zero)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quant(x, s, z):
    return np.clip(qround(np.asarray(x, np.float64) / s) + z, -128, 127).astype(np.int8)


def time_tables(s, z):
    """int8 sin/cos of hour (24 x 2) and day of year (367 x 2, index = doy 1..366) like prepare()."""
    h = np.arange(24)
    d = np.arange(367)
    th = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1).astype(np.float32)
    td = np.stack([np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)], 1).astype(np.float32)
    return quant(th, s, z), quant(td, s, z)


def select_seed(col, eps=0.10, seeds=range(5)):
    """Seed with the lowest VAL int8 tx at eps (model choice on validation only)."""
    best = None
    for s in seeds:
        p = cm.out_dir(col, s) / "results.json"
        if p.exists():
            tx = json.loads(p.read_text())["lstm"]["i8"]["val"]["dps"][str(eps)][0]
            best = min(best or (tx, s), (tx, s))
    if best is None:
        raise SystemExit(f"no trained models for {col}, run compare_models.py --clock first")
    return best[1]


class Node:
    """One variable: int8 LSTM model + quantisation tables + replay data (TEST split, L h warm-up)."""

    def __init__(self, var, data=None, seed=None, eps=0.10, backend="tflm"):
        cm.set_clock(True)
        self.var, self.col = var, VARS[var]
        self.seed = select_seed(self.col, eps) if seed is None else seed
        self.path = cm.out_dir(self.col, self.seed) / "lstm_native_integer_quant.tflite"
        self.backend = backend
        self.model = tflm_int8.Model(self.path)
        self.si, self.zi = self.model.in_scale, self.model.in_zp
        self.so, self.zo = self.model.out_scale, self.model.out_zp
        self.ops = sorted(set(self.model.op_names))
        if backend == "tflite":
            import tensorflow as tf
            self.it = tf.lite.Interpreter(
                model_path=str(self.path),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            self.it.allocate_tensors()
            self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
        elif backend != "tflm":
            raise ValueError(f"backend {backend!r}")

        d = cm.prepare(str(cm.data_path(self.col, data)), self.col)
        self.d = d
        self.lo, self.scale = d["lo"], d["scale"]
        n_va = d["split"][1]
        self.t0 = n_va - L                 # replay starts L hours before TEST -> warm-up = last L val hours
        self.n = len(d["y"]) - self.t0
        self.y = d["y"][self.t0:].astype(np.float32)
        self.qz = quant(d["z"][self.t0:], self.si, self.zi)
        idx = d["idx"][self.t0:]
        self.hour = idx.hour.to_numpy().astype(np.uint8)
        self.doy = idx.day_of_year.to_numpy().astype(np.uint16)
        self.ts = idx
        self.qh, self.qd = time_tables(self.si, self.zi)
        qo = np.arange(-128, 128)
        self.out2in = quant((qo - self.zo) * self.so, self.si, self.zi)   # prediction -> buffer value

    def window(self, buf, k):
        """int8 model input [L, 5] for replay hour k from the shared buffer (hours k-L..k-1)."""
        j = np.arange(k - L, k)
        return np.concatenate([buf[j, None], self.qh[self.hour[j]], self.qd[self.doy[j]]], 1)

    def predict(self, buf, k):
        """int8 output (h = 1) of the model for replay hour k (what TFLite Micro on the ESP32 computes)."""
        if self.backend == "tflm":
            return int(self.model.predict(self.window(buf, k))[0])
        return self.predict_tflite(self.window(buf, k))

    def predict_tflite(self, q):
        """Same with the desktop TFLite interpreter (NOT bit-exact with TFLite Micro, for comparison)."""
        q = np.asarray(q, np.int32)
        if self.inp["dtype"] == np.int8:
            x = q.astype(np.int8)
        else:
            x = (np.float32(q - self.zi) * np.float32(self.si)).astype(np.float32)
        self.it.reset_all_variables()       # UNIDIRECTIONAL_SEQUENCE_LSTM keeps h/c between invokes
        self.it.set_tensor(self.inp["index"], x.reshape(self.inp["shape"]))
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).reshape(-1)[0]
        if self.out["dtype"] == np.int8:
            return int(y)
        return int(np.clip(qround(y / self.so) + self.zo, -128, 127))

    def value(self, qo):
        """Reconstructed value in the variable's unit from the int8 prediction."""
        return float(self.lo + self.scale * (qo - self.zo) * self.so)

    def is_test(self, k):
        return k >= L


def crc(buf, k):
    """CRC-32 (zlib) of the last L buffer entries up to and including replay hour k."""
    return zlib.crc32(buf[k - L + 1:k + 1].astype(np.int8).tobytes())


class Sensor:
    """Sensor-side DPS for one variable; mirrors firmware/main/main.cc."""

    def __init__(self, node, eps):
        self.nd, self.eps = node, eps
        self.buf = np.zeros(node.n, np.int8)

    def step(self, k):
        """-> (transmit?, y, q) for replay hour k; the warm-up (first L hours) is always transmitted."""
        nd = self.nd
        if k >= L:
            qo = nd.predict(self.buf, k)
            # explicit float64 (np.float32 - float would stay float32 under NEP 50); main.cc does the same
            # in double with the exported val[] table, so the send decision is bit-identical
            if abs(float(nd.y[k]) - nd.value(qo)) <= float(self.eps) * float(nd.scale):
                self.buf[k] = nd.out2in[qo + 128]
                return False, None, None
        self.buf[k] = nd.qz[k]
        return True, float(nd.y[k]), int(nd.qz[k])
