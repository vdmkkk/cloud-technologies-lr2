import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
SCENARIOS = {"stable": "Стабильная сеть", "churn": "Churn и контрольный сбой",
             "mass": "Разовый массовый сбой"}
ALGORITHMS = {"tapestry": ("Tapestry", "#176d72"), "ping-pong": ("Ping-pong", "#b84d2e")}
LOOKUP_METRICS = {"hops": "Хопы", "latency_ms": "Задержка, мс", "messages": "Сообщения / поиск"}


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    if not values:
        return dict(mean=None, sd=None, median=None, p95=None)
    return dict(mean=round(mean(values), 8), sd=round(stdev(values), 8) if len(values) > 1 else 0,
                median=round(float(np.median(values)), 8), p95=round(float(np.percentile(values, 95)), 8))


def indexed(rows):
    result = {(s, a): [] for s in SCENARIOS for a in ALGORITHMS}
    for row in rows:
        result[row["scenario"], row["algorithm"]].append(row)
    return result


def recovery(cfg, scenario, rows, series):
    if scenario == "stable":
        return None, None, None
    shock = cfg["churn_shock_s"] if scenario == "churn" else cfg["mass_start_s"]
    baseline_end = shock - cfg["timeout_s"]
    before = [int(row["success"]) for row in rows
              if baseline_end - 60 <= float(row["started_s"]) < baseline_end]
    reference = 100 * mean(before)
    threshold = reference - cfg["recovery_tolerance_pp"]
    k = cfg["recovery_windows"]
    after = [row for row in series if row["t_s"] >= shock]
    for idx in range(len(after) - k + 1):
        if all(row["success_pct"] >= threshold for row in after[idx:idx + k]):
            return after[idx]["t_s"] - shock, reference, threshold
    return None, reference, threshold


def analyze(data):
    cfg = json.loads((data / "config_used.json").read_text(encoding="utf-8"))
    lookups = indexed(read(data / "lookups.csv"))
    samples = indexed(read(data / "windows.csv"))
    step = cfg["sample_s"]
    windows = cfg["duration_s"] // step
    stats, series = [], []
    for s in SCENARIOS:
        paired = [lookups[s, a] for a in ALGORITHMS]
        pair_keys = ("lookup", "started_s", "source", "key", "owner")
        for pair in zip(*paired, strict=True):
            if any(pair[0][prop] != pair[1][prop] for prop in pair_keys):
                raise ValueError(f"Unpaired lookups in {s}")
        for a in ALGORITHMS:
            rows, system = lookups[s, a], samples[s, a]
            if len(rows) != cfg["lookups"] or len(system) != windows:
                raise ValueError(f"Incomplete run for {s}/{a}")
            groups = [[] for _ in range(windows)]
            for row in rows:
                groups[int(float(row["started_s"]) // step)].append(row)
            throughput = []
            for i, sample in enumerate(system):
                group = groups[i]
                successful = [row for row in group if row["success"] == "1"]
                width = int(sample["active_nodes"])
                uptime = float(sample["active_node_s"])
                overhead = int(sample["maintenance_messages"])
                throughput.append(dict(scenario=s, algorithm=a, t_s=i * step, active_nodes=width,
                    lookups=len(group), successes=len(successful), success_pct=100 * len(successful) / len(group),
                    routing_entries=int(sample["routing_entries"]) / width,
                    maintenance_per_node_s=overhead / uptime, maintenance_messages=overhead,
                    **{metric: mean(float(row[metric]) for row in successful) if successful else None
                       for metric in LOOKUP_METRICS}))
            series.extend(throughput)

            ok = [row for row in rows if row["success"] == "1"]
            rec, ref, threshold = recovery(cfg, s, rows, throughput)
            counts = {reason: sum(row["reason"] == reason for row in rows) for reason in
                      sorted({row["reason"] for row in rows} - {"ok"})}
            values = dict(scenario=s, algorithm=a, count=len(rows), successes=len(ok),
                          success_pct=100 * len(ok) / len(rows), recovery_s=rec, baseline_pct=ref,
                          threshold_pct=threshold, reasons=counts)
            for metric in LOOKUP_METRICS:
                values[metric] = summarize([float(row[metric]) for row in ok])
            active_nodes = np.array([int(sample["active_nodes"]) for sample in system])
            sizes = np.array([int(sample["routing_entries"]) for sample in system])
            values["routing_entries"] = float(sizes.sum() / active_nodes.sum())
            values["mean_active_nodes"] = sum(float(sample["active_node_s"]) for sample in system) / cfg["duration_s"]
            values["maintenance_total"] = sum(int(sample["maintenance_messages"]) for sample in system)
            values["maintenance_per_node_s"] = values["maintenance_total"] / sum(
                float(sample["active_node_s"]) for sample in system)
            stats.append(values)
    for row in stats:
        if row["scenario"] == "stable" and row["successes"] != row["count"]:
            raise ValueError("A stable run lost reachable keys")
    (data / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    table = []
    for row in stats:
        flat = {}
        for key, value in row.items():
            if key == "reasons":
                continue
            if isinstance(value, dict):
                flat.update({f"{key}_{name}": val for name, val in value.items()})
            else:
                flat[key] = value
        table.append(flat)
    write(data / "summary.csv", table)
    write(data / "timeseries.csv", series)
    return cfg, lookups, series, stats


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.labelcolor": "#253453", "text.color": "#17243d",
        "axes.edgecolor": "#c7d1dc", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#44536a", "ytick.color": "#44536a", "axes.titleweight": "bold",
        "grid.color": "#e6ebef", "axes.axisbelow": True, "savefig.facecolor": "white",
        "figure.facecolor": "white", "font.size": 10
    })


def distributions(data, lookups):
    fig, axs = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for i, (scenario, title) in enumerate(SCENARIOS.items()):
        for j, (metric, label) in enumerate(LOOKUP_METRICS.items()):
            ax = axs[i, j]
            values = [[float(x[metric]) for x in lookups[scenario, a] if x["success"] == "1"]
                      for a in ALGORITHMS]
            if metric == "hops":
                for vals, (name, color) in zip(values, ALGORITHMS.values()):
                    counts = np.bincount(np.array(vals, dtype=int), minlength=7) / len(vals) * 100
                    ax.plot(np.arange(len(counts)), counts, marker="o", color=color, label=name)
                ax.set_ylim(-3, 105)
                ax.set_xlim(-0.2, 6.2)
                ax.set_ylabel("% успешных")
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            else:
                boxes = ax.boxplot(values, orientation="horizontal", widths=.45, whis=(5, 95), showfliers=False,
                                   patch_artist=True, medianprops={"color": "#16283e", "linewidth": 1.6})
                for box, (_, color) in zip(boxes["boxes"], ALGORITHMS.values()):
                    box.set(facecolor=color, alpha=.72, edgecolor=color)
                ax.set_yticks([1, 2], ["Tapestry", "Ping-pong"])
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(0, 1.25 * max(max(vals) for vals in values))
            ax.set_title(f"{title}\n{label}", fontsize=9, loc="left")
            ax.grid(axis="x" if j else "y")
    axs[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(data / "distributions.png", dpi=180)
    plt.close(fig)


def timelines(data, cfg, series):
    labels = dict(**LOOKUP_METRICS, success_pct="Успех, %", routing_entries="Записей на активный узел",
                  maintenance_per_node_s="Служебных сообщений / узел / с")
    for s in SCENARIOS:
        fig, axs = plt.subplots(3, 2, figsize=(10.8, 7.4), sharex=True, layout="constrained")
        for ax, (metric, label) in zip(axs.flat, labels.items()):
            values = []
            for a, (name, color) in ALGORITHMS.items():
                lines = [row for row in series if row["scenario"] == s and row["algorithm"] == a]
                values.extend(row[metric] for row in lines if row[metric] is not None)
                ax.plot([row["t_s"] for row in lines], [row[metric] for row in lines], color=color, label=name,
                        linewidth=1.45)
            if s != "stable":
                shock = cfg["churn_shock_s"] if s == "churn" else cfg["mass_start_s"]
                ax.axvline(shock, color="#a6afbb", linewidth=.9, linestyle="--")
                ax.axvspan(shock, shock + cfg["mass_max_down_s"], color="#cbd3df", alpha=.2)
            if metric in ("latency_ms", "messages"):
                ax.set_yscale("log")
            elif metric == "success_pct":
                ax.set_ylim(max(0, min(values) - 4), 101.5)
            else:
                ax.set_ylim(bottom=0)
            ax.set_title(label, fontsize=11, loc="left")
            ax.grid(axis="y")
        for ax in axs[-1, :]:
            ax.set_xlabel("Начало 10-секундного окна, с")
        axs.flat[0].legend(loc="center right", frameon=False)
        fig.savefig(data / f"time_{s}.png", dpi=180)
        plt.close(fig)


def recovery_chart(data, cfg, series, stats):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.65), layout="constrained")
    for ax, s in zip(axs, ("churn", "mass")):
        shock = cfg["churn_shock_s"] if s == "churn" else cfg["mass_start_s"]
        end = min(shock + 160, cfg["duration_s"])
        ax.axvspan(shock, shock + cfg["mass_max_down_s"], color="#cbd3df", alpha=.25)
        values = []
        for algo, (name, color) in ALGORITHMS.items():
            rows = [r for r in series if r["scenario"] == s and r["algorithm"] == algo
                    and shock - 60 <= r["t_s"] < end]
            values.extend(r["success_pct"] for r in rows)
            summary = next(x for x in stats if x["scenario"] == s and x["algorithm"] == algo)
            ax.plot([r["t_s"] for r in rows], [r["success_pct"] for r in rows], ".-",
                    linewidth=1.5, label=name, color=color)
            ax.axhline(summary["threshold_pct"], color=color, linewidth=.9, linestyle=":")
            if summary["recovery_s"] is not None:
                t = shock + summary["recovery_s"]
                y = next(r["success_pct"] for r in series if r["scenario"] == s and r["algorithm"] == algo
                         and r["t_s"] == t)
                ax.scatter(t, y, marker="D", s=52, color=color, edgecolor="white", zorder=4)
        ax.set_ylim(min(values) - 3, 102)
        ax.set_title(SCENARIOS[s], loc="left")
        ax.set_xlabel("Начало окна, с")
        ax.set_ylabel("Успешные запросы, %")
        ax.grid(axis="y")
    axs[0].legend(frameon=False, loc="lower right")
    fig.savefig(data / "recovery.png", dpi=190)
    plt.close(fig)


def main():
    data = ROOT / "results"
    cfg, lookups, series, stats = analyze(data)
    style()
    distributions(data, lookups)
    timelines(data, cfg, series)
    recovery_chart(data, cfg, series, stats)


if __name__ == "__main__":
    main()
