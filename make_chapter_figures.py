"""Figures for the book chapter (LaTeX, LateX/springer_template/fig).

  .venv\\Scripts\\python make_chapter_figures.py            # all figures whose inputs exist
  .venv\\Scripts\\python make_chapter_figures.py --trace    # also the DPS trace (runs the int8 LSTM, SOLETE)

Inputs: out/[jena/|nrel/]dps_energy[_20min|_10min].json (dps_energy.py), out/accuracy/<ds>_1h.json
(accuracy_metrics.py), on-chip benchmark numbers (out/dps_energy.md, ESP32-S3 section).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "out"
FIG = ROOT / "LateX" / "springer_template" / "fig"

# reference categorical palette (dataviz skill, light mode, fixed order); persistence = neutral gray
C = {"persistence": "#8a8a8a", "mlp": "#257de0", "lstm": "#f47230", "cnn_lstm": "#00b894"}
LBL = {"persistence": "Persistence", "mlp": "MLP", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
# in transmission figures the persistence forecaster inside the DPS is send-on-delta
LBL_SCHEME = {**LBL, "persistence": "Send-on-delta"}
MK = {"persistence": "s", "mlp": "o", "lstm": "^", "cnn_lstm": "D"}
HATCH = {"persistence": "", "mlp": "//", "lstm": "\\\\", "cnn_lstm": ".."}
MODELS = ("persistence", "mlp", "lstm", "cnn_lstm")
DS = {"solete": "SOLETE", "jena": "Jena", "nrel": "NREL"}
STEPS = {"1h": "1 h", "20min": "20 min", "10min": "10 min"}
EPS = ("0.02", "0.05", "0.1")

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.bbox": "tight", "savefig.dpi": 300, "lines.linewidth": 1.6})


def energy_json(ds, step):
    return OUT / ("" if ds == "solete" else ds) / ("dps_energy.json" if step == "1h" else f"dps_energy_{step}.json")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("->", FIG / f"{name}.pdf")


# ---------------------------------------------------------------- energy saving vs eps, per step
def fig_energy():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
    w = 0.2
    hatch = {"persistence": "", "mlp": "////", "lstm": "\\\\\\\\", "cnn_lstm": "...."}   # finer than HATCH
    with plt.rc_context({"hatch.linewidth": 0.45}):
        for ax, step in zip(axs, STEPS):
            J = [json.loads(energy_json(ds, step).read_text()) for ds in DS if energy_json(ds, step).exists()]
            for i, m in enumerate(MODELS):
                v = [100 * np.mean([j["summary"]["models"][m][e]["rebase"]["saving"]["Wi-Fi"] for j in J])
                     for e in EPS]
                x = np.arange(3) + (i - 1.5) * w
                ax.bar(x, v, w * 0.88, color=C[m], hatch=hatch[m], edgecolor="white", linewidth=0.5,
                       label=LBL_SCHEME[m], zorder=2)
            ax.set_xticks(range(3), ["2 %", "5 %", "10 %"])
            ax.tick_params(axis="x", length=0)
            ax.set_title(f"sampling step {STEPS[step]}")
            ax.set_ylim(40, 100)
            ax.grid(axis="x", visible=False)
        axs[1].set_xlabel("tolerance ε [% of range]")
        axs[0].set_ylabel("energy saving [%]")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97),
                   handlelength=1.6, columnspacing=1.8)
        fig.tight_layout(w_pad=1.0)
    save(fig, "fig_energy_saving")


# ---------------------------------------------------------------- MAE reduction vs persistence over steps
def fig_mae_steps():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.95), sharey=True)
    for ax, ds in zip(axs, DS):
        for m in ("mlp", "lstm", "cnn_lstm"):
            y = []
            for step in STEPS:
                p = energy_json(ds, step)
                J = json.loads(p.read_text())["per_var"]
                vs = [v for v in ("temp", "hum", "pres", "wind") if v in J]
                y.append(100 * np.mean([1 - J[v]["models"][m]["mae"] / J[v]["models"]["persistence"]["mae"] for v in vs]))
            ax.plot(range(3), y, marker=MK[m], color=C[m], label=LBL[m], markersize=5)
        ax.set_xticks(range(3), list(STEPS.values()))
        ax.set_title(DS[ds])
        ax.set_xlabel("sampling step")
        ax.set_ylim(0, 40)
    axs[0].set_ylabel("MAE reduction vs persistence [%]")
    axs[0].legend(frameon=False, loc="lower left")
    save(fig, "fig_mae_vs_step")


# ---------------------------------------------------------------- RMSE / R2 vs horizon (accuracy_metrics.py)
def fig_horizon():
    p = OUT / "accuracy" / "solete_1h.json"
    if not p.exists():
        print("skip fig_horizon (no out/accuracy/solete_1h.json)")
        return
    J = json.loads(p.read_text())["per_var"]
    ps = OUT / "review" / "seasonal_acc_solete.json"        # review_extra.py seasacc
    SEA = json.loads(ps.read_text()) if ps.exists() else {}
    names = {"temp": "Temperature [°C]", "hum": "Rel. humidity [–]", "pres": "Pressure [hPa]",
             "wind": "Wind speed [m/s]", "ghi": "GHI [kW/m²]"}
    vs = [v for v in names if v in J]
    fig, axs = plt.subplots(2, len(vs), figsize=(7.0, 2.7), sharex=True)
    h = np.arange(1, 25)
    style = {"persistence": dict(ls="--", marker=None), "mlp": dict(ls="-", marker="o"),
             "lstm": dict(ls="-.", marker="^"), "cnn_lstm": dict(ls=":", marker="D")}
    for c, v in enumerate(vs):
        for m in MODELS:
            if m not in J[v]["models"] or "rmse_h" not in J[v]["models"][m]:
                continue
            R = J[v]["models"][m]
            kw = dict(color=C[m], label=LBL[m], lw=1.3, markevery=(1 + 2 * MODELS.index(m) % 4, 6), markersize=3.2,
                      **style[m])
            axs[0, c].plot(h, R["rmse_h"], **kw)
            axs[1, c].plot(h, R["r2_h"], **kw)
        if v in SEA:
            kw = dict(color="#7b5ea7", label="Seasonal naive", lw=1.2, ls=(0, (1, 1)))
            axs[0, c].plot(h, SEA[v]["rmse_h"], **kw)
            axs[1, c].plot(h, SEA[v]["r2_h"], **kw)
        axs[0, c].set_title(names[v], fontsize=8)
        axs[1, c].set_xlabel("horizon k [h]")
        axs[1, c].set_ylim(-2.5, 1)
        axs[1, c].set_xticks([1, 6, 12, 18, 24])
    axs[0, 0].set_ylabel("RMSE")
    axs[1, 0].set_ylabel("R²")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.align_ylabels(axs[:, 0])
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    save(fig, "fig_rmse_r2_horizon")


# ---------------------------------------------------------------- ESP32-S3 latency / memory (measured)
def fig_esp32():
    arch = ("mlp", "lstm", "cnn_lstm")
    lat = {"mlp": 0.82, "lstm": 10.72, "cnn_lstm": 6.77}           # ms, mean, out/dps_energy.md (bench.cc)
    init = {"mlp": 1.30, "lstm": 1.63, "cnn_lstm": 2.30}            # ms, AllocateTensors
    flash = {"mlp": 19.5, "lstm": 10.9, "cnn_lstm": 14.4}           # kB model
    arena = {"mlp": 2.85, "lstm": 3.37, "cnn_lstm": 3.65}           # kB tensor arena
    macs = {"mlp": 13.3, "lstm": 114.4, "cnn_lstm": 77.4}           # k MAC
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1))
    x = np.arange(3)
    for ax, (d, t) in zip(axs, ((lat, "inference latency [ms]"), (flash, "model size in flash [kB]"),
                                (arena, "tensor arena in RAM [kB]"))):
        b = ax.bar(x, [d[a] for a in arch], 0.6, color=[C[a] for a in arch],
                   hatch=None, edgecolor="white")
        for a, r in zip(arch, b):
            r.set_hatch(HATCH[a])
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{d[a]:.2f}" if d[a] < 10 else f"{d[a]:.1f}",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [LBL[a] for a in arch])
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    save(fig, "fig_esp32_resources")


# ---------------------------------------------------------------- DPS trace (int8 LSTM vs send-on-delta)
def trace(f, t_from, t_to, eps, mode):
    """lh.dps with the sink reconstruction returned (same logic)."""
    import long_horizon as lh
    d = f.d
    y, thr = d["y"], float(eps) * float(d["scale"])
    buf = f.new_buffer()
    rec, tx, P, k, last = [], [], None, 0, t_from - 1
    for t in range(t_from, t_to):
        if P is None or k == lh.H:
            P, k = f.plan(buf, t), 0
        if abs(float(y[t]) - float(P[0][k])) <= thr:
            rec.append(float(P[0][k])); tx.append(False)
            buf[t] = P[1][k]; k += 1
        else:
            rec.append(float(y[t])); tx.append(True)
            if mode == "rebase" and t - 1 > last:
                lh.rebase(buf, last, t, int(f.meas[t]) - int(P[1][k]) if buf.dtype == np.int8
                          else float(f.meas[t]) - float(P[1][k]))
            buf[t] = f.meas[t]; last = t; P = None
    return np.array(rec), np.array(tx)


def fig_trace(var="temp", days=6, eps=0.10):
    """Representative window: the int8 LSTM is the deployed seed, both schemes run over the whole test part, and
    the shown 6-day window (starting at midnight) is the one whose message counts of both schemes are closest to
    their test-part means (sum of relative deviations)."""
    import compare_models as cm
    import long_horizon as lh
    from dps_live import VARS
    d = lh.data(var)
    a0, b0 = d["split"][1], len(d["y"])
    seed = lh.deployed_seed(VARS[var], "lstm")
    rows = [("persistence", lh.make(var, "persistence")), ("lstm", lh.make(var, "lstm", seed))]
    full = {m: trace(f, a0, b0, eps, "rebase") for m, f in rows}
    w = 24 * days
    first = (24 - d["idx"][a0].hour) % 24
    starts = range(first, b0 - a0 - w + 1, 24)
    mean = {m: full[m][1].mean() * w for m in full}
    cost = lambda s0: sum(abs(full[m][1][s0:s0 + w].sum() - mean[m]) / mean[m] for m in full)
    s0 = min(starts, key=cost)
    a, b = a0 + s0, a0 + s0 + w
    y = d["y"][a:b].astype(float)
    thr = eps * d["scale"]
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 2.35), sharex=True)
    t = np.arange(w)
    for ax, (m, f) in zip(axs, rows):
        rec, tx = full[m][0][s0:s0 + w], full[m][1][s0:s0 + w]
        ax.fill_between(t, rec - thr, rec + thr, color=C[m], alpha=0.15, lw=0, label="gateway value ± ε")
        ax.plot(t, y, color="#222222", lw=1.1, label="measurement")
        ax.step(t, rec, where="mid", color=C[m], lw=1.4, label="gateway reconstruction")
        ax.plot(t[tx], y[tx], ls="none", marker="v", ms=5, color="#c0392b", label="transmission")
        ax.set_title(f"{LBL_SCHEME[m] if m == 'persistence' else 'Anchored DPS, int8 LSTM'}: "
                     f"{tx.sum()} messages in {w} h ({100 * tx.mean():.1f} %; whole test part "
                     f"{100 * full[m][1].mean():.1f} %)", loc="left", fontsize=8)
        ax.set_ylabel("temperature [°C]")
        ax.set_ylim(min(y.min(), rec.min()) - thr - 1, max(y.max(), rec.max()) + thr + 1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout(h_pad=0.6)
    axs[1].set_xlabel(f"hour from {d['idx'][a]:%d %B %Y} (SOLETE, ε = 10 % of range = {thr:.2f} °C)")
    axs[1].set_xticks(range(0, w + 1, 24))
    save(fig, "fig_dps_trace")
    print(f"trace window {d['idx'][a]} .. {d['idx'][b - 1]}, seed {seed}")


# ---------------------------------------------------------------- message difference network - SoD (dot plot)
def fig_delta():
    """Messages of each network minus send-on-delta [percentage points] for every dataset-variable pair
    (temperature, humidity, pressure, wind), per step and eps; dots = pairs, marker = mean, bar = 95 % CI of the
    mean over the pairs (t distribution). Hourly: with heartbeats (review_extra.py sv); sub-hourly: dps_energy.json."""
    T975 = {9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160}   # t quantiles, df = pairs - 1
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
    nets = ("mlp", "lstm", "cnn_lstm")
    rng = np.random.default_rng(0)
    for ax, step in zip(axs, STEPS):
        for i, m in enumerate(nets):
            for j, e in enumerate(EPS):
                dv = []
                for ds in DS:
                    pr = OUT / "review" / f"sv_{ds}_{step}.json"
                    if step == "1h" and pr.exists():
                        S = json.loads(pr.read_text())["per_var"]
                        dv += [100 * (S[v]["summary"][m][e]["tx_hb"] - S[v]["summary"]["persistence"][e]["tx_hb"])
                               for v in ("temp", "hum", "pres", "wind") if v in S]
                    else:
                        J = json.loads(energy_json(ds, step).read_text())["per_var"]
                        dv += [100 * (J[v]["models"][m][e]["rebase"]["tx"] - J[v]["models"]["persistence"][e]["rebase"]["tx"])
                               for v in ("temp", "hum", "pres", "wind") if v in J]
                dv = np.array(dv)
                x = j + (i - 1) * 0.25
                ax.plot(x + rng.uniform(-0.06, 0.06, len(dv)), dv, ls="none", marker=MK[m], ms=2.6, color=C[m],
                        alpha=0.45, mec="none")
                ci = T975[len(dv) - 1] * dv.std(ddof=1) / np.sqrt(len(dv))
                ax.errorbar(x, dv.mean(), yerr=ci, marker=MK[m], ms=5, color=C[m], mec="white", mew=0.6,
                            capsize=2, lw=1.2, label=LBL[m] if j == 0 else None)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(range(3), ["2 %", "5 %", "10 %"])
        ax.set_title(f"step {STEPS[step]}")
        ax.set_xlabel("tolerance ε (of range)")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("messages minus send-on-delta [pp]")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_delta_messages")


def tab_accuracy():
    """templates/tab_accuracy.tex: RMSE and R^2 (24-step, pooled; TEST; mean over seeds) from out/accuracy."""
    names = {"temp": "Temperature [$^\\circ$C]", "hum": "Rel. humidity [--]", "pres": "Pressure [hPa]",
             "wind": "Wind speed [m/s]", "ghi": "GHI [kW/m$^2$]"}
    rows = []
    for ds in DS:
        p = OUT / "accuracy" / f"{ds}_1h.json"
        if not p.exists():
            continue
        J = json.loads(p.read_text())["per_var"]
        vs = [v for v in names if v in J]
        for i, v in enumerate(vs):
            M = J[v]["models"]
            rm = {m: M[m]["rmse_all"] for m in MODELS if m in M}
            r2 = {m: M[m]["r2_all"] for m in MODELS if m in M}
            fmt = lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.2f}"
            cell = lambda d, m, best: ("--" if m not in d else
                                       (f"\\textbf{{{fmt(d[m])}}}" if m == best else fmt(d[m])))
            b_rm, b_r2 = min(rm, key=rm.get), max(r2, key=r2.get)
            first = f"\\multirow{{{len(vs)}}}{{*}}{{{DS[ds]}}}" if i == 0 else ""
            rows.append(f"{first} & {names[v]} & " + " & ".join(cell(rm, m, b_rm) for m in MODELS) + " & "
                        + " & ".join(cell(r2, m, b_r2) for m in MODELS) + " \\\\")
        rows.append("\\midrule")
    if not rows:
        return
    rows[-1] = "\\bottomrule"
    (FIG.parent / "tab_accuracy.tex").write_text("\n".join(rows) + "\n", encoding="utf8")
    print("->", FIG.parent / "tab_accuracy.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    fig_delta()
    fig_horizon()
    if args.trace:
        fig_trace()
