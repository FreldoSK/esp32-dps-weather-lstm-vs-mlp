"""TF part, one seed: MLP via ONNX -> onnx2tf (-tb tf_converter) -> TFLite f32 / int8, LSTM via native
Keras LSTM (UNIDIRECTIONAL_SEQUENCE_LSTM) rebuilt from the torch weights. Evaluates MAE + DPS on val/test.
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
from compare_models import H, L, eval_sets, out_dir, prepare, score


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
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:])
        raise SystemExit(f"onnx2tf failed for {name}")
    return TFLite(o / f"{name}_float32.tflite"), TFLite(o / f"{name}_integer_quant.tflite")


def native_lstm(out):
    """Keras 2 (tf_keras) LSTM with torch weights -> TFLite fuses it into UNIDIRECTIONAL_SEQUENCE_LSTM.
    Keras 3 LSTM becomes a WHILE loop instead (and int8 calibration of it segfaults)."""
    import tf_keras
    w = np.load(out / "lstm_weights.npz")
    calib = np.load(out / "calib_lstm.npy")
    hid = w["lstm_weight_hh_l0"].shape[1]
    inp = tf_keras.Input((L, cm.NF), batch_size=1)
    lstm = tf_keras.layers.LSTM(hid)              # gate order i,f,g(c),o == torch
    fc = tf_keras.layers.Dense(H)
    model = tf_keras.Model(inp, fc(lstm(inp)))
    lstm.set_weights([w["lstm_weight_ih_l0"].T, w["lstm_weight_hh_l0"].T, w["lstm_bias_ih_l0"] + w["lstm_bias_hh_l0"]])
    fc.set_weights([w["fc_weight"].T, w["fc_bias"]])

    paths = {}
    for kind in ("float32", "integer_quant"):
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if kind == "integer_quant":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = lambda: ([c[None].astype(np.float32)] for c in calib)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        paths[kind] = out / f"lstm_native_{kind}.tflite"
        paths[kind].write_bytes(conv.convert())
    return TFLite(paths["float32"]), TFLite(paths["integer_quant"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clock", action="store_true")
    args = ap.parse_args()
    cm.set_clock(args.clock)
    out = out_dir(args.target, args.seed)

    res = json.loads((out / "torch_results.json").read_text())
    d = prepare(args.data, args.target)
    sets = eval_sets(d)

    print(f"[seed {args.seed}] [tf] converting ...", flush=True)
    tfl = {"mlp": onnx2tf("mlp", out), "lstm": native_lstm(out)}
    for name, models in tfl.items():
        print(f"[seed {args.seed}] [tf] evaluating {name} ...", flush=True)
        for kind, m in zip(("f32", "i8"), models):
            res[name][kind] = {s: score(np.stack([m(x) for x in X]), lambda x, t: m(x)[0], d, ts, a, b)
                               for s, (X, ts, a, b) in sets.items()} | {"kb": m.kb, "ops": m.ops}
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
