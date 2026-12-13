import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats as st

import analytic
from model import LAM, MU, P_FAIL, SIM_TIME, TARGET_WAIT, run_replication

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
CS = (3, 4, 5, 6) 
BASE_SEED = 363_000 


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    h = st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def replicate(c, reps, **kw):
    rows = []
    for r in range(reps):
        s = run_replication(c, seed=BASE_SEED + r, **kw)
        rows.append({
            "c": c, "rep": r + 1,
            "avg_wait_s": s.avg_wait() * 60,
            "max_queue": s.max_queue(),
            "avg_queue": s.time_avg_queue(),
            "utilization": s.utilization(),
            "down_fraction": s.down_fraction(),
            "share_wait_over_30s": s.share_over_target(),
            "arrivals": s.arrivals,
            "completed": s.completed,
            "failures": s.failures,
        })
    return rows


def summarize(df, keys=("c",)):
    out = []
    for key, g in df.groupby(list(keys)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        for col in ("avg_wait_s", "max_queue", "avg_queue", "utilization",
                    "down_fraction", "share_wait_over_30s", "failures"):
            m, h = ci95(g[col])
            row[col] = m
            row[col + "_ci"] = h
        row["reps"] = len(g)
        out.append(row)
    return pd.DataFrame(out)


def verification(reps):
    rows = []
    rho = analytic.utilization(LAM, MU, 5)
    wq = analytic.mmc_wq(LAM, MU, 5) * 60
    rho_eff = analytic.utilization(LAM, analytic.effective_mu(), 5)

    df = pd.DataFrame(replicate(5, reps, p_fail=0.0))
    m, h = ci95(df["utilization"])
    mw, hw = ci95(df["avg_wait_s"])
    rows.append(["No failures, %d x 60 min" % reps, rho, m, h, wq, mw, hw])

    df = pd.DataFrame(replicate(5, 10, p_fail=0.0, sim_time=2000.0))
    m, h = ci95(df["utilization"])
    mw, hw = ci95(df["avg_wait_s"])
    rows.append(["No failures, 10 x 2000 min", rho, m, h, wq, mw, hw])

    df = pd.DataFrame(replicate(5, 10, sim_time=2000.0))
    occ = df["utilization"] + df["down_fraction"]
    m, h = ci95(occ)
    rows.append(["Failures on, 10 x 2000 min (busy + down)", rho_eff, m, h,
                 np.nan, np.nan, np.nan])

    out = pd.DataFrame(rows, columns=[
        "scenario", "rho_theory", "util_sim", "util_ci",
        "Wq_theory_s", "Wq_sim_s", "Wq_ci"])
    return out


COLORS = {3: "#257de0", 4: "#f47230", 5: "#00b894", 6: "#f2a600"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_queue_over_time(path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(CS), 1, figsize=(8, 7.5), sharex=True)
    for ax, c in zip(axes, CS):
        s = run_replication(c, seed=BASE_SEED)          # replication 1
        t = np.append(s.q_times, SIM_TIME)
        q = np.append(s.q_values, s.q_values[-1])
        ax.step(t, q, where="post", color=COLORS[c], linewidth=1.6)
        _style(ax)
        ax.set_ylim(bottom=0)
        ax.text(0.01, 0.93, f"c = {c}   (max {s.max_queue()}, "
                f"{s.failures} failures)", transform=ax.transAxes,
                fontsize=10, color=INK, va="top", weight="bold")
        ax.set_ylabel("Orders\nwaiting", color=INK2, fontsize=9)
    axes[-1].set_xlabel("Simulated time (minutes)", color=INK2)
    fig.suptitle("Queue length over time, one replication per c "
                 "(same random numbers)", color=INK, fontsize=12, x=0.02,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparison(summary, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    xs = [f"c = {c}" for c in summary["c"]]
    cols = [COLORS[c] for c in summary["c"]]
    panels = [
        ("avg_wait_s", "Average wait (s)", True),
        ("max_queue", "Maximum queue length", False),
        ("utilization", "Utilization (busy share)", False),
    ]
    for ax, (col, title, log) in zip(axes, panels):
        vals, err = summary[col].values, summary[col + "_ci"].values
        ax.bar(xs, vals, color=cols, width=0.6, yerr=err, capsize=4,
               error_kw={"ecolor": INK2, "linewidth": 1})
        _style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(top=vals.max() * 4)
            ax.axhline(30, color=INK, linestyle="--", linewidth=1)
            ax.text(len(xs) - 0.5, 30 * 1.15, "30 s target", ha="right",
                    fontsize=9, color=INK)
        for i, v in enumerate(vals):
            label = (f"{v:.1f}" if col == "avg_wait_s" else
                     f"{v:.0f}" if col == "max_queue" else f"{v:.2f}")
            y = v * 1.25 if log else v + (err[i] if err[i] > 0 else 0)
            ax.text(i, y, label, ha="center", va="bottom", fontsize=9,
                    color=INK)
    fig.suptitle(f"Configurations compared (mean of {int(summary['reps'][0])}"
                 " replications, error bars = 95% CI)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sensitivity(sens, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ps = sorted(sens["p_fail"].unique())
    width = 0.8 / len(ps)
    shades = ["#9dc8f7", "#257de0", "#0f4a96"]       # one-hue ordinal ramp
    cs = sorted(sens["c"].unique())
    for j, p in enumerate(ps):
        g = sens[sens["p_fail"] == p].set_index("c").loc[cs]
        x = np.arange(len(cs)) + (j - (len(ps) - 1) / 2) * width
        ax.bar(x, g["avg_wait_s"], width * 0.92, color=shades[j],
               yerr=g["avg_wait_s_ci"], capsize=3,
               error_kw={"ecolor": INK2, "linewidth": 1},
               label=f"failure probability {p:.0%}")
        for xi, v in zip(x, g["avg_wait_s"]):
            ax.text(xi, v * 1.25, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                    ha="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.axhline(30, color=INK, linestyle="--", linewidth=1)
    ax.text(-0.45, 33, "30 s target", ha="left", fontsize=9)
    ax.set_ylim(top=sens["avg_wait_s"].max() * 4)
    ax.set_xticks(range(len(cs)), [f"c = {c}" for c in cs])
    _style(ax)
    ax.set_ylabel("Average wait (s, log scale)", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Sensitivity of average wait to the failure probability",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)

    p1 = pd.DataFrame(analytic.table(CS))
    p1.to_csv(os.path.join(RES, "analytic.csv"), index=False)
    print("P1 analytic\n", p1.round(3).to_string(index=False), "\n")

    ver = verification(args.reps)
    ver.to_csv(os.path.join(RES, "verification.csv"), index=False)
    print("P2 verification\n", ver.round(4).to_string(index=False), "\n")

    raw = pd.DataFrame([row for c in CS for row in replicate(c, args.reps)])
    raw.to_csv(os.path.join(RES, "replications.csv"), index=False)
    summary = summarize(raw)
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print("result variant summary\n", summary.round(3).to_string(index=False), "\n")

    sens_rows = []
    for p in (0.0, P_FAIL, 0.05):
        for c in (4, 5, 6):
            for row in replicate(c, args.reps, p_fail=p):
                row["p_fail"] = p
                sens_rows.append(row)
    sens = summarize(pd.DataFrame(sens_rows), keys=("p_fail", "c"))
    sens.to_csv(os.path.join(RES, "sensitivity.csv"), index=False)
    print("Sensitivity\n", sens[["p_fail", "c", "avg_wait_s", "avg_wait_s_ci",
          "utilization", "down_fraction"]].round(3).to_string(index=False))

    plot_queue_over_time(os.path.join(FIG, "queue_length_over_time.png"))
    plot_comparison(summary, os.path.join(FIG, "comparison.png"))
    plot_sensitivity(sens, os.path.join(FIG, "sensitivity.png"))

    ok = summary[summary["avg_wait_s"] + summary["avg_wait_s_ci"]
                 < TARGET_WAIT * 60]
    best = int(ok["c"].min()) if len(ok) else None
    print(f"\nSmallest c whose 95% CI upper bound on average wait is below "
          f"30 s: {best}")


if __name__ == "__main__":
    main()
