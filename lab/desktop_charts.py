from bisect import bisect_right
from collections import defaultdict
from statistics import mean

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter


MODE_NAMES = {
    "sequential": "Sequential",
    "multiprocessing": "Multi-core",
    "distributed": "Distributed",
}
MODE_COLORS = {
    "sequential": "#2563EB",
    "multiprocessing": "#0F766E",
    "distributed": "#C2410C",
}
INK = "#142831"
MUTED = "#40555F"


def worker_rows(metrics):
    workers = metrics.get("workers") or {}
    return [(str(name), values) for name, values in workers.items() if isinstance(values, dict)]


def worker_seconds(values):
    return values.get("task_time_s", values.get("busy_s", 0))


def timeline_balance_summary(tasks):
    if not tasks:
        return ""
    by_worker = defaultdict(float)
    for task in tasks:
        by_worker[task["worker"]] += max(0.0, task["end_s"] - task["start_s"])
    totals = list(by_worker.values())
    total_time = sum(totals)
    if len(totals) <= 1 or total_time <= 0:
        return f"1 worker · total compute {total_time * 1000:.2f} ms"
    busiest = max(totals)
    least = min(totals)
    mean_busy = total_time / len(totals)
    share = 100.0 * busiest / total_time
    imbalance = busiest / mean_busy if mean_busy > 0 else 1.0
    return (
        f"{len(totals)} workers · busiest share {share:.1f}% · "
        f"max/min {busiest * 1000:.2f} / {least * 1000:.2f} ms · "
        f"load imbalance {imbalance:.2f}× (1.00× = ideal)"
    )


def create_figure():
    return Figure(figsize=(10, 6.2), dpi=96, facecolor="white", layout="constrained")


def _axis(axis, title, unit=None):
    axis.set_title(title, loc="left", fontsize=11, color=INK, pad=10, weight="bold")
    if unit:
        axis.set_ylabel(unit, fontsize=8, color=MUTED)
    axis.tick_params(axis="both", labelsize=8, colors=MUTED, length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#D4DEDF")
    axis.grid(axis="y", color="#E7EFED", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _empty(axis, message):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.text(0.5, 0.5, message, ha="center", va="center", fontsize=9, color=MUTED,
              transform=axis.transAxes)


def _mode_key(row):
    mode = row["mode"]
    return (mode, (row.get("scheduler_address") or "") if mode == "distributed" else "")


def _modes(rows):
    remote = sorted({address for _, address in map(_mode_key, rows) if address})
    keys = [(mode, "") for mode in MODE_NAMES] + [("distributed", address) for address in remote]
    labels = {(mode, ""): label for mode, label in MODE_NAMES.items()}
    if remote:
        labels[("distributed", "")] = "Dask local"
        for index, address in enumerate(remote, 1):
            labels[("distributed", address)] = "Dask remote" if len(remote) == 1 else f"Dask remote {index}"
    return keys, labels


def draw_performance(figure, rows, chunk_size, workers):
    figure.clear()
    grid = figure.add_gridspec(2, 2)
    mode_axis = figure.add_subplot(grid[0, 0])
    worker_axis = figure.add_subplot(grid[0, 1])
    chunk_axis = figure.add_subplot(grid[1, :])
    keys, labels = _modes(rows)
    same_chunk = [row for row in rows if row["chunk_size"] == chunk_size]
    fallback_seq = [row for row in rows if row["mode"] == "sequential"]
    if not any(row["mode"] == "sequential" for row in same_chunk) and fallback_seq:
        scaling_rows = same_chunk + fallback_seq
    else:
        scaling_rows = same_chunk
    same_workers = [row for row in rows if row["mode"] == "sequential" or row["workers"] == workers]
    mode_rows = [row for row in same_workers if row["chunk_size"] == chunk_size]
    if not any(row["mode"] == "sequential" for row in mode_rows) and fallback_seq:
        mode_rows = mode_rows + fallback_seq
    _draw_mode_time(mode_axis, mode_rows, keys, labels)
    _draw_scaling(worker_axis, scaling_rows, keys, labels)
    _draw_chunk_time(chunk_axis, same_workers, keys, labels)


def _draw_mode_time(axis, rows, keys, labels):
    _axis(axis, "Execution time by mode", "Mean seconds")
    partitions = defaultdict(list)
    for row in rows:
        partitions[_mode_key(row)].append(row["elapsed_s"])
    if not partitions:
        _empty(axis, "No runs at these settings.")
        return
    for index, key in enumerate(keys):
        times = partitions[key]
        if times:
            value = mean(times)
            axis.bar(index, value, width=0.57, color=MODE_COLORS[key[0]])
            axis.annotate(f"{value:.3g} s", (index, value), xytext=(0, 4), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, color=INK)
    axis.margins(y=0.18)
    axis.set_ylim(bottom=0)
    axis.set_xticks(range(len(keys)), [labels[key] for key in keys],
                    rotation=24 if len(keys) > 3 else 0, ha="right" if len(keys) > 3 else "center")
    axis.set_xlim(-0.6, len(keys) - 0.4)


def _draw_scaling(axis, rows, keys, labels):
    _axis(axis, "Speedup and efficiency", "Speedup (×)")
    baseline = [row["elapsed_s"] for row in rows if row["mode"] == "sequential"]
    partitions = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["mode"] != "sequential" and row["elapsed_s"] > 0:
            partitions[_mode_key(row)][row["workers"]].append(row["elapsed_s"])
    if not baseline or not partitions:
        _empty(axis, "Use matching sequential and parallel runs.")
        return

    efficiency_axis = axis.twinx()
    efficiency_axis.set_ylabel("Efficiency", fontsize=8, color=MUTED)
    efficiency_axis.tick_params(labelsize=8, length=0, colors=MUTED)
    efficiency_axis.yaxis.set_major_formatter(PercentFormatter(1))
    efficiency_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    efficiency_axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    baseline_time = mean(baseline)
    for index, key in enumerate(keys):
        measures = partitions.get(key)
        if not measures:
            continue
        counts = sorted(measures)
        speedups = [baseline_time / mean(measures[count]) for count in counts]
        color = MODE_COLORS[key[0]]
        marker = ("o", "^", "D", "v")[index % 4] if key[1] else "o"
        axis.plot(counts, speedups, marker=marker, color=color, linewidth=1.5, label=labels[key])
        efficiency_axis.plot(counts, [speedup / count for speedup, count in zip(speedups, counts)],
                             "s--", linewidth=1.2, markersize=4, color=color)

    counts = sorted({count for measures in partitions.values() for count in measures})
    axis.plot(counts, counts, linestyle=":", color="#94A3B8", linewidth=1.1, label="Ideal speedup")
    axis.set_xlim(counts[0] - 0.25, counts[-1] + 0.25)
    if len(counts) <= 8:
        axis.set_xticks(counts)
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    axis.set_xlabel("Workers", fontsize=8, color=MUTED)
    axis.set_ylim(bottom=0)
    efficiency_axis.set_ylim(bottom=0, top=max(1.05, efficiency_axis.get_ylim()[1]))
    handles, _ = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, marker="s", linestyle="--", label="Efficiency (%)"))
    axis.legend(handles=handles, loc="best", frameon=False, fontsize=7)


def _draw_chunk_time(axis, rows, keys, labels):
    _axis(axis, "Chunk size and total execution time", "Mean seconds")
    partitions = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["chunk_size"] > 0:
            partitions[_mode_key(row)][row["chunk_size"]].append(row["elapsed_s"])
    if not partitions:
        _empty(axis, "No runs at these settings.")
        return
    seen = set()
    for index, key in enumerate(keys):
        measures = partitions.get(key)
        if not measures:
            continue
        sizes = sorted(measures)
        seen.update(sizes)
        marker = ("o", "^", "D", "v")[index % 4] if key[1] else "o"
        axis.plot(sizes, [mean(measures[size]) for size in sizes], marker=marker, linewidth=1.5,
                  color=MODE_COLORS[key[0]], linestyle="--" if key[1] else "-", label=labels[key])

    axis.set_xlabel("Points per chunk (log scale)", fontsize=8, color=MUTED)
    axis.set_ylim(bottom=0)
    axis.set_xscale("log")
    if len(seen) <= 8:
        axis.set_xticks(sorted(seen))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.legend(loc="best", frameon=False, fontsize=8)


def draw_timeline(figure, tasks):
    figure.clear()
    axis = figure.add_subplot()
    _axis(axis, "Worker timeline")
    if not tasks:
        _empty(axis, "Choose a run with recorded task timings.")
        return axis, []
    by_worker = defaultdict(list)
    for task in tasks:
        by_worker[task["worker"]].append(task)
    labels = sorted(by_worker)
    indexes = []
    chart_start = min(task["start_s"] for task in tasks)
    chart_end = max(task["end_s"] for task in tasks)
    minimum_width = 1e-7

    for index, worker in enumerate(labels):
        track = sorted(by_worker[worker], key=lambda task: task["start_s"])
        indexes.append(([task["start_s"] for task in track], track))
        bars = defaultdict(list)
        for task_index, task in enumerate(track):
            start = task["start_s"]
            duration = max(task["end_s"] - start, minimum_width)
            bars[bool(task.get("retries")), task_index % 2].append((start, duration))
            if len(tasks) <= 25 and duration >= (chart_end - chart_start) * 0.07:
                axis.text(start + duration * 0.5, index, str(task["task"]), ha="center", va="center",
                          fontsize=8, color="white", zorder=3)
        for (recovered, alternate), intervals in bars.items():
            colors = ("#B75D3D", "#9D492E") if recovered else ("#007C72", "#1F927D")
            axis.broken_barh(intervals, (index - 0.29, 0.58), facecolors=colors[alternate])

    axis.set_yticks(range(len(labels)), labels)
    axis.set_ylim(len(labels) - 0.42, -0.58)
    margin = max((chart_end - chart_start) * 0.025, minimum_width)
    axis.set_xlim(chart_start - margin, chart_end + margin)
    axis.grid(axis="x", color="#E7EFED", linewidth=0.8)
    axis.set_xlabel("Seconds since runtime started", fontsize=8, color=MUTED)
    return axis, indexes


def timeline_task(indexes, x, y):
    row = round(y)
    if row < 0 or row >= len(indexes) or abs(row - y) > 0.29:
        return None
    starts, tasks = indexes[row]
    position = bisect_right(starts, x) - 1
    if position >= 0 and x <= tasks[position]["end_s"]:
        return tasks[position]
    return None
