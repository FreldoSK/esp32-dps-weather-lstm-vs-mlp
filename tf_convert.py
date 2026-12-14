"""TF part, one seed: MLP via ONNX -> onnx2tf (-tb tf_converter) -> TFLite f32 / int8, LSTM via native
Keras LSTM (UNIDIRECTIONAL_SEQUENCE_LSTM) rebuilt from the torch weights; CNN-LSTM the same way with a
Conv1D (PAD + CONV_2D) in front. Evaluates MAE + DPS on val/test.
Run by compare_models.py in a separate process (never import torch here).

Note: onnx2tf turns the ONNX LSTM into a WHILE loop and its int8 calibration segfaults (TF 2.19/2.20),
so the LSTM goes through tf_keras instead."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

import compare_models as cm
from compare_models import H, eval_sets, out_dir, prepare, score


class TFLite:
    def __init__(self, path):
        self.path = Path(path)
        self.it = tf.lite.Interpreter(   # no XNNPACK -> real op list, closer to TFLM kernels
            model_path=str(path),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.ops = sorted({o["op_name"] for o in self.it._get_ops_details()})

    def __call__(self, x):                      # x: single sample, any shape with L*NF elements
        x = x.reshape(self.inp["shape"]).astype(np.float32)
        s, z = self.inp["quantization"]
        if self.inp["dtype"] != np.float32:
            x = np.clip(np.round(x / s + z), -128, 127).astype(self.inp["dtype"])
        self.it.reset_all_variables()   # UNIDIRECTIONAL_SEQUENCE_LSTM keeps h/c state between invokes
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).reshape(-1)
        s, z = self.out["quantization"]
        return (y.astype(np.float32) - z) * s if self.out["dtype"] != np.float32 else y

    @property
    def kb(self):
        return self.path.stat().st_size / 1024


def onnx2tf(name, out):
    o = out / f"{name}_tf"
    exe = str(Path(sys.executable).with_name("onnx2tf.exe"))
    cmd = [exe, "-i", str(out / f"{name}.onnx"), "-o", str(o), "-tb", "tf_converter",
           "-oiqt", "-cind", "input", str(out / f"calib_{name}.npy"), "[0.0]", "[1.0]", "-kat", "input", "-n"]
    for attempt in range(2):     # under heavy load onnx2tf occasionally exits 0 without writing the .tflite
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:])
            raise SystemExit(f"onnx2tf failed for {name}")
        if (o / f"{name}_integer_quant.tflite").exists() and (o / f"{name}_float32.tflite").exists():
            break
        print(f"onnx2tf wrote no .tflite for {name} (attempt {attempt + 1}); stderr tail:\n{r.stderr[-1500:]}", flush=True)
    return TFLite(o / f"{name}_float32.tflite"), TFLite(o / f"{name}_integer_quant.tflite")


def native_lstm(out, name="lstm"):
    """Keras 2 (tf_keras) LSTM with torch weights -> TFLite fuses it into UNIDIRECTIONAL_SEQUENCE_LSTM.
    Keras 3 LSTM becomes a WHILE loop instead (and int8 calibration of it segfaults).
    name="cnn_lstm": ZeroPadding1D(1) + Conv1D(stride) + ReLU in front (== torch Conv1d padding=1)."""
    import tf_keras
    w = np.load(out / f"{name}_weights.npz")
    calib = np.load(out / f"calib_{name}.npy")
    hid = w["lstm_weight_hh_l0"].shape[1]
    inp = tf_keras.Input((cm.L, cm.NF), batch_size=1)
    x = inp
    conv = None
    if name == "cnn_lstm":
        conv = tf_keras.layers.Conv1D(cm.CNN_CH, cm.CNN_K, strides=cm.CNN_S, activation="relu")
        x = conv(tf_keras.layers.ZeroPadding1D(1)(x))
    lstm = tf_keras.layers.LSTM(hid)              # gate order i,f,g(c),o == torch
    fc = tf_keras.layers.Dense(H)
    model = tf_keras.Model(inp, fc(lstm(x)))
    if conv is not None:                          # torch [out,in,k] -> keras [k,in,out]
        conv.set_weights([w["conv_weight"].transpose(2, 1, 0), w["conv_bias"]])
    lstm.set_weights([w["lstm_weight_ih_l0"].T, w["lstm_weight_hh_l0"].T, w["lstm_bias_ih_l0"] + w["lstm_bias_hh_l0"]])
    fc.set_weights([w["fc_weight"].T, w["fc_bias"]])

    paths = {}
    for kind in ("float32", "integer_quant"):
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if kind == "integer_quant":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = lambda: ([c[None].astype(np.float32)] for c in calib)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        paths[kind] = out / f"{name}_native_{kind}.tflite"
        paths[kind].write_bytes(conv.convert())
    return TFLite(paths["float32"]), TFLite(paths["integer_quant"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clock", action="store_true")
    ap.add_argument("--hist", type=int, default=24)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    if args.models:
        cm.MODELS = tuple(args.models)
    cm.set_clock(args.clock)
    cm.set_hist(args.hist)
    out = out_dir(args.target, args.seed)

    res = json.loads((out / "torch_results.json").read_text())
    d = prepare(args.data, args.target)
    sets = eval_sets(d)

    print(f"[seed {args.seed}] [tf] converting ...", flush=True)
    conv = {"mlp": lambda: onnx2tf("mlp", out), "lstm": lambda: native_lstm(out),
            "cnn_lstm": lambda: native_lstm(out, "cnn_lstm")}
    tfl = {name: conv[name]() for name in cm.MODELS}
    for name, models in tfl.items():
        print(f"[seed {args.seed}] [tf] evaluating {name} ...", flush=True)
        for kind, m in zip(("f32", "i8"), models):
            res[name][kind] = {s: score(np.stack([m(x) for x in X]) + cm.last_z(X), lambda x, t: m(x)[0] + float(cm.last_z(x)[0]),
                                        d, ts, a, b)
                               for s, (X, ts, a, b) in sets.items()} | {"kb": m.kb, "ops": m.ops}
    prev = out / "results.json"               # keep converted results of models not in this run
    if prev.exists():
        for k, v in json.loads(prev.read_text()).items():
            if k in ("mlp", "lstm", "cnn_lstm") and k not in tfl:
                res[k] = v
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
