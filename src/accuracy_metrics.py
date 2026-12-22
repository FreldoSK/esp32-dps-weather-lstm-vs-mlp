"""Forecast accuracy with MAE, RMSE and R^2: persistence vs int8 MLP / LSTM / CNN-LSTM.

Same evaluation as dps_energy.py (TEST split, open-loop 24-step forecasts on the true history, int8 networks
through the bit-exact TFLM port, seeds 0-4), extended with RMSE and the coefficient of determination R^2.
All metrics are in physical units, pooled over the 24 horizons ("all") and for the first step ("h1").
    R^2 = 1 - sum (y - y_hat)^2 / sum (y - mean(y))^2      (mean over the pooled test targets)

  $env:DPS_DATASET="jena"; $env:DPS_STEP="10min"; .venv\\Scripts\\python src\\accuracy_metrics.py  # -> out/accuracy/jena_10min.json
  .venv\\Scripts\\python src\\accuracy_metrics.py --report                                         # -> out/accuracy/accuracy.md
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out" / "accuracy"
MODELS = ("persistence", "mlp", "lstm", "cnn_lstm")
SEEDS = (0, 1, 2, 3, 4)
LABEL = {"persistence": "Persistence", "mlp": "MLP", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
DS = ("solete", "jena", "nrel")
STEPS = ("1h", "20min", "10min")


def metrics(y_hat, y):
    out = {}
    for k, sl in (("all", slice(None)), ("h1", slice(0, 1))):
        e = y_hat[:, sl] - y[:, sl]
        yy = y[:, sl]
        sst = float(((yy - yy.mean()) ** 2).sum())
        out[k] = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                  "r2": float(1 - (e ** 2).sum() / sst)}
    e = y_hat - y                                       # per horizon h = 1..H
    out["rmse_h"] = np.sqrt((e ** 2).mean(0)).tolist()
    out["r2_h"] = (1 - (e ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist()
    return out


def run_var(var):
    import compare_models as cm
    import dps_energy as de
    import long_horizon as lh
    from dps_live import VARS
    d = lh.data(var)
    n_tr, n_va = d["split"]
    a, b = n_va, len(d["y"])
    _, _, ts = cm.windows(d, a, b)
    y = d["y"][ts[:, None] + np.arange(lh.H)].astype(np.float64)
    res = {"var": var, "col": VARS[var], "unit": d["unit"], "scale": float(d["scale"]), "models": {}}
    for name in MODELS:
        seeds = SEEDS if name in de.NN else [None]
        if name in de.NN:          # models trained on another PC may be missing here: use the seeds present
            seeds = [s for s in seeds if (cm.out_dir(VARS[var], s) / lh.MODEL_FILE[name]).exists()]
            if not seeds:
                print(f"[{cm.DATASET} {cm.STEP} {var}] {name}: no int8 model, skipped", flush=True)
                continue
        per = [metrics(de.make(var, name, s).forecast(ts), y) for s in seeds]
        R = res["models"][name] = {"seeds": [s for s in seeds if s is not None]}
        for k in ("all", "h1"):
            for m in ("mae", "rmse", "r2"):
                x = np.array([p[k][m] for p in per])
                R[f"{m}_{k}"], R[f"{m}_{k}_std"] = float(x.mean()), float(x.std())
        for k in ("rmse_h", "r2_h"):
            R[k] = np.mean([p[k] for p in per], axis=0).tolist()
        print(f"[{cm.DATASET} {cm.STEP} {var}] {name}: RMSE {R['rmse_all']:.4f} R2 {R['r2_all']:.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    import compare_models as cm
    import dps_energy as de
    from dps_live import VARS
    avail = [v for v in VARS if VARS[v] in cm.TARGETS and (cm.STEP == "1h" or v in de.COMMON)]
    with Pool(min(args.jobs, len(avail))) as p:
        per_var = {r["var"]: r for r in p.map(run_var, avail)}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("_resid" if cm.RESID else "") + (f"_tr{cm.TRAIN_HOURS}" if cm.TRAIN_HOURS else "")
    f = OUT / f"{cm.DATASET}_{cm.STEP}{tag}.json"
    f.write_text(json.dumps({"dataset": cm.DATASET, "step": cm.STEP, "per_var": per_var}, indent=1))
    print(f"-> {f}")


def report():
    md = ["# Forecast accuracy: MAE, RMSE, R² (TEST split, 24-step open-loop, int8 networks, mean ± std over 5 seeds)", ""]
    for step in STEPS:
        for ds in DS:
            f = OUT / f"{ds}_{step}.json"
            if not f.exists():
                continue
            J = json.loads(f.read_text())
            md += [f"## {ds} {step}", "", "| Variable | Model | MAE (24 h) | RMSE (24 h) | R² (24 h) | RMSE h=1 | R² h=1 |",
                   "|---|---|---:|---:|---:|---:|---:|"]
            for v, r in J["per_var"].items():
                for m, R in r["models"].items():
                    md.append(f"| {v} [{r['unit']}] | {LABEL[m]} | {R['mae_all']:.4f} | {R['rmse_all']:.4f} ± {R['rmse_all_std']:.4f} | "
                              f"{R['r2_all']:.3f} ± {R['r2_all_std']:.3f} | {R['rmse_h1']:.4f} | {R['r2_h1']:.3f} |")
            md.append("")
    (OUT / "accuracy.md").write_text("\n".join(md), encoding="utf8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
