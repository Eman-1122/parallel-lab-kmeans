"""Build the assignment report from the saved benchmark and recovery evidence."""

import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "experiments"
MODES = ("sequential", "multiprocessing", "distributed")
MODENAME = {"sequential": "Sequential", "multiprocessing": "Multiprocessing", "distributed": "Dask"}
POLICIES = ("static", "dynamic", "guided")
INK = "#191919"
MUTED = "#494949"
RULE = "#b6b6b6"
SERIES = ("#141414", "#565656", "#828282", "#a3a3a3")
WIDTH = 170 * mm


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def selected(records, group, **config):
    return [record for record in records if record.get("group") == group and all(
        record["config"].get(key) == value for key, value in config.items())]


def average(records, *path):
    values = []
    for record in records:
        value = record
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            values.append(value)
    return fmean(values) if values else None


def number(value, digits=3):
    return "n/a" if value is None else f"{value:,.{digits}f}"


def pct(value, digits=2):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def verify_comparisons(records):
    cohorts = defaultdict(list)
    for record in records:
        if record["group"] in {"scale", "clusters", "delivery"}:
            config = record["config"]
            key = (record["group"], config["size"], config["seed"], config["clusters"],
                   config["chunk_size"], config.get("data_sha256"))
            cohorts[key].append(record)
    comparable = [group for group in cohorts.values() if {rec["config"]["mode"] for rec in group} == set(MODES)]
    matching = sum(all(group[0]["result"] == run["result"] for run in group[1:]) for group in comparable)
    return matching, len(comparable)


def paragraph(text, style):
    return Paragraph(escape(str(text)), style)


def styles():
    def style(name, **settings):
        return ParagraphStyle(name, fontName=settings.pop("fontName", "Helvetica"),
                              textColor=colors.HexColor(settings.pop("color", INK)), **settings)
    return {
        "cover": style("Cover", fontName="Times-Bold", fontSize=31, leading=35, spaceAfter=9),
        "title": style("Title", fontName="Times-Bold", fontSize=21, leading=24, spaceAfter=9),
        "subtitle": style("Subtitle", fontName="Times-Italic", fontSize=11, leading=15, spaceAfter=10),
        "heading": style("Heading", fontName="Times-Bold", fontSize=13, leading=16,
                         spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "body": style("Body", fontName="Times-Roman", fontSize=11, leading=15, spaceAfter=8),
        "small": style("Small", fontName="Times-Roman", color=MUTED, fontSize=9.5, leading=12.5, spaceAfter=6),
        "cell": style("Cell", fontName="Times-Roman", fontSize=9, leading=11.5),
        "cell_number": style("Numeric cell", fontName="Times-Roman", fontSize=9, leading=11.5, alignment=TA_RIGHT),
        "table_head": style("Table head", fontName="Times-Bold", fontSize=9, leading=11.5),
        "code": style("Code", fontName="Courier", fontSize=8.3, leading=12),
    }


class Report:
    def __init__(self):
        self.story = []
        self.styles = styles()
        self.figure_number = 0

    def add(self, text, style="body"):
        self.story.append(paragraph(text, self.styles[style]))

    def page(self, label, title, subtitle=None):
        self.story.append(PageBreak())
        self.add(f"{label}. {title}" if label.startswith("Appendix") else title, "title")
        if subtitle:
            self.add(subtitle, "subtitle")

    def table(self, headers, rows, widths, numeric=(), padding=4.5):
        cells = [[paragraph(item, self.styles["table_head"]) for item in headers]]
        cells.extend([[paragraph(item, self.styles["cell_number" if index in numeric else "cell"])
                       for index, item in enumerate(row)] for row in rows])
        table = Table(cells, colWidths=[WIDTH * value / sum(widths) for value in widths],
                      repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 0.7, colors.HexColor(INK)),
            ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.HexColor(INK)),
            ("LINEBELOW", (0, -1), (-1, -1), 0.55, colors.HexColor(INK)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ]))
        self.story.extend([table, Spacer(1, 3 * mm)])

    def figure(self, figure, height):
        for axis in figure.axes:
            legend = axis.get_legend()
            legend_lines = legend.get_lines() if legend is not None else []
            for line in [*axis.lines, *legend_lines]:
                if line.get_color() in SERIES and line.get_marker() == "o":
                    index = SERIES.index(line.get_color())
                    line.set_marker(("o", "s", "^", "D")[index])
                    line.set_linestyle(("-", "--", "-.", ":")[index])
        height += 10
        figure.set_figheight(height / 25.4)
        stream = io.BytesIO()
        figure.savefig(stream, format="png", dpi=180, facecolor="white")
        plt.close(figure)
        stream.seek(0)
        self.story.append(Image(stream, width=WIDTH, height=height * mm))
        captions = (
            "Elapsed time includes input preparation and worker startup. Each point is a three-run mean.",
            "Speedup relative to one sequential process (left) and speedup per worker (right).",
            "Wall time, driver overhead and cumulative task time for the same 100,000 points.",
            "Assignment of the same 32 unequal chunks under static and dynamic scheduling.",
        )
        self.figure_number += 1
        self.add(f"Figure {self.figure_number}. {captions[self.figure_number - 1]}", "small")

    def write(self, destination):
        document = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=20 * mm,
                                     rightMargin=20 * mm, topMargin=21 * mm, bottomMargin=20 * mm,
                                     title="Parallel Lab | Large-scale K-Means", author="Parallel Lab")
        document.build(self.story, onFirstPage=footer, onLaterPages=footer)


def footer(canvas, document):
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(A4[0] / 2, 11 * mm, str(document.page))


def axes_style(axes):
    axes.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axes.tick_params(axis="both", length=0, labelsize=8, colors=MUTED)
    axes.grid(axis="y", color=RULE, linewidth=.65)
    axes.set_axisbelow(True)
    axes.xaxis.label.set_color(MUTED)
    axes.yaxis.label.set_color(MUTED)


SIZES = (10_000, 100_000, 1_000_000)
CHUNKS = (100, 1_000, 10_000, 50_000)


def baseline(records, size):
    return average(selected(records, "scale", size=size, mode="sequential"), "elapsed_s")


def workers_for(run):
    config = run["config"]
    return 1 if config["mode"] == "sequential" else config["workers"]


def driver_time(run):
    metrics = run["metrics"]
    return metrics.get("dispatch_s", 0) + metrics.get("result_collection_s", 0)


def utilization(run):
    task_seconds = sum(worker["busy_s"] for worker in run["metrics"]["workers"].values())
    return ratio(task_seconds, run["elapsed_s"] * workers_for(run))


def busiest_share(run):
    durations = [worker["busy_s"] for worker in run["metrics"]["workers"].values()]
    return ratio(max(durations, default=0), sum(durations))


def average_measure(records, measure):
    values = [value for run in records if (value := measure(run)) is not None]
    return fmean(values) if values else None


def speed_efficiency(reference, records, workers):
    speedup = ratio(reference, average(records, "elapsed_s"))
    return speedup, ratio(speedup, workers)


def cover(report, records, members):
    report.story.append(Spacer(1, 22 * mm))
    report.add("Distributed Processing / Final Project", "subtitle")
    report.add("Parallel K-Means on a single machine", "cover")
    report.add("A comparison of sequential Python, multiprocessing and Dask Distributed", "subtitle")
    report.story.append(Spacer(1, 8 * mm))
    report.add("Team members", "heading")
    report.add(", ".join(members) if members else "____________________________________________")
    report.story.append(Spacer(1, 12 * mm))
    report.add("Abstract", "heading")
    serial = baseline(records, 1_000_000)
    pool = average(selected(records, "workers", size=1_000_000, workers=4,
                            mode="multiprocessing"), "elapsed_s")
    dask = average(selected(records, "workers", size=1_000_000, workers=4,
                            mode="distributed"), "elapsed_s")
    report.add(f"On one million two-dimensional points, a single process took {number(serial)} s "
               f"to fit four clusters. With four workers, multiprocessing took {number(pool)} s "
               f"and a local Dask cluster took {number(dask)} s. Each time is the mean of three "
               "complete runs, including worker startup and shutdown.")
    report.add("All three modes used the same initial centers and returned the same cluster sizes, "
               "centers and inertia on the delivery dataset. A separate worker-restart test checked "
               "whether repeating unfinished assignments changed the final result.")


def architecture_diagram():
    drawing = Drawing(WIDTH, 167)
    border = colors.HexColor(RULE)
    text = colors.HexColor(INK)
    fill = colors.white

    def box(x, y, width, title, subtitle):
        drawing.add(Rect(x, y, width, 39, rx=0, ry=0, strokeColor=border,
                         fillColor=fill))
        drawing.add(String(x + 8, y + 24, title, fontName="Helvetica-Bold", fontSize=9, fillColor=text))
        drawing.add(String(x + 8, y + 11, subtitle, fontName="Helvetica", fontSize=7.5, fillColor=text))

    def arrow(x, y, end_x, end_y):
        drawing.add(Line(x, y, end_x, end_y, strokeColor=colors.HexColor(MUTED), strokeWidth=0.9))
        if x == end_x:
            coordinates = [end_x, end_y, end_x - 3, end_y + 4, end_x + 3, end_y + 4]
        else:
            coordinates = [end_x, end_y, end_x - 4, end_y - 3, end_x - 4, end_y + 3]
        drawing.add(Polygon(coordinates, fillColor=colors.HexColor(MUTED), strokeColor=None))

    box(0, 117, 111, "Configure & Run", "Load or generate points")
    box(128, 117, 169, "Experiment coordinator", "Chunking, scheduling and convergence")
    box(315, 117, 166, "Monitoring engine", "CPU, RAM, progress and worker activity")
    box(128, 61, 169, "Computational engine", "Sequential / multiprocessing / Dask")
    box(315, 61, 166, "Live Monitor", "Responsive display and failure events")
    box(128, 5, 169, "Results engine", "Reduce sums and counts, save history")
    box(315, 5, 166, "Results screen", "Four charts, history and exports")
    for start, end in (((111, 136), (128, 136)), ((297, 136), (315, 136)),
                       ((212, 117), (212, 100)), ((398, 117), (398, 100)),
                       ((212, 61), (212, 44)), ((297, 24), (315, 24))):
        arrow(*start, *end)
    return drawing


def design(report):
    report.page("Introduction and system design", "Parallel K-Means")
    report.add("Each K-Means iteration assigns every point to its nearest center, then replaces each center with "
               "the mean of its assigned points. With N points, K centers and D dimensions, assignment costs "
               "O(NKD). Workers compute assignments on separate chunks using the same centers. The driver waits "
               "for all chunks before updating the centers for the next iteration.")
    report.story.append(architecture_diagram())
    report.add("One iteration", "heading")
    report.add("A fixed random seed selects distinct row indices for the initial centers. Each chunk returns "
               "counts and coordinate sums by cluster, plus its total squared distance. The driver combines "
               "partials in chunk order so that task completion order cannot change floating-point sums. "
               "Ties go to the first center, and empty clusters keep their previous centers.")
    report.add("The run stops when the largest center shift meets the tolerance or the iteration limit is reached. "
               "If the last update changed the centers, a final assignment pass scores those centers.")
    report.table(["Mode", "Assignment and reduction"], [
        ("Sequential", "The driver assigns each chunk and reduces the partials in one process."),
        ("Multiprocessing", "Local Python worker processes assign chunks through process pools."),
        ("Dask Distributed", "The Dask scheduler sends work to LocalCluster worker processes."),
    ], [40, 130])


def setup(report, records):
    report.page("Experimental setup", "Workloads and measurements")
    report.table(["Host and software", "Configuration"], [
        ("Windows host", "Windows 11 build 26300, Intel Core i7-13700HX with 16 physical and 24 logical cores, "
         "15.7 GiB usable RAM."),
        ("Runtime", "Python 3.14.4, NumPy 2.5.5, Dask Distributed 2026.11.0 and psutil 7.2.2. Matplotlib 3.11.2 "
         "renders figures. Scikit-learn 1.9.1 is used by the independent correctness check."),
    ], [42, 128])
    report.add("Controlled inputs", "heading")
    report.add("The synthetic data come from five Gaussian components in two dimensions. The main study uses "
               "seed 42, K = 4, at most 100 iterations and a center-shift tolerance of 0.0001. Both parallel "
               "modes use guided scheduling unless the experiment varies the policy.")
    report.table(["Study", "Cases changed from the primary setup"], [
        ("Scale", "10,000, 100,000 and 1,000,000 points, all three modes, chunks of 10,000 and two parallel workers."),
        ("Cluster count", "100,000 points, K = 3, 4 and 7, all three modes."),
        ("Worker count", "1,000,000 points, one, two and four workers for multiprocessing and Dask."),
        ("Chunk size", "100,000 points, two Dask workers, guided scheduling, chunks of 100, 1,000, 10,000 and 50,000."),
        ("Scheduling", "1,000,000 points, four multiprocessing workers and 25,000 points per chunk."),
        ("Published dataset", "100,000 customer locations from Waddah Ali's Order Delivery Dataset, K = 7, all three modes."),
    ], [42, 128])
    keys = Counter((record["group"], json.dumps(record["config"], sort_keys=True)) for record in records)
    repetitions = sorted(set(keys.values()))
    if repetitions:
        repeat = str(repetitions[0]) if len(repetitions) == 1 else f"{repetitions[0]} to {repetitions[-1]}"
        report.add(f"The study ran {len(keys)} configurations on one host, with {repeat} completed runs per "
                   "configuration. Runs did not overlap. Tables and performance curves use arithmetic means. "
                   "Elapsed time covers backend startup, data preparation, clustering and shutdown.")
    report.add("Resource scope", "heading")
    report.add("Peak RAM is the largest sum of resident memory across the local process tree, sampled every "
               "250 ms. Shared pages can count once per process, and brief peaks can fall between samples. "
               "CPU is mean host-wide utilization. Short runs can end before the first usable sample.", "small")


def scale_page(report, records):
    report.page("Results / chart 1", "Execution time by dataset size", "Matched K-Means inputs on all three backends")
    figure, axes = plt.subplots(figsize=(6.69, 2.15), layout="constrained")
    axes_style(axes)
    for mode, color in zip(MODES, SERIES):
        data = [(size, average(selected(records, "scale", size=size, mode=mode), "elapsed_s")) for size in SIZES]
        data = [(x, y) for x, y in data if y is not None and y > 0]
        if data:
            axes.plot(*zip(*data), color=color, marker="o", markersize=5, label=MODENAME[mode], linewidth=1.8)
    axes.set(xscale="log", yscale="log", ylabel="Mean elapsed time (s)", xlabel="Points")
    axes.set_xticks(SIZES, labels=["10,000", "100,000", "1,000,000"])
    axes.minorticks_off()
    axes.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=INK)
    report.figure(figure, 54.5)
    rows = []
    for size in SIZES:
        for mode in MODES:
            runs = selected(records, "scale", size=size, mode=mode)
            rows.append((f"{size:,}", MODENAME[mode], number(average(runs, "elapsed_s")),
                         number(average_measure(runs, driver_time), 4),
                         number(average(runs, "metrics", "task_time_s"), 3),
                         number(average(runs, "peak_memory_mb"), 1),
                         number(average(runs, "metrics", "mean_host_cpu_percent"), 1)))
    report.table(["Points", "Mode", "Wall (s)", "Driver (s)", "Compute (s)", "Peak MiB", "CPU %"],
                 rows, [25, 37, 22, 22, 24, 22, 18], numeric=(2, 3, 4, 5, 6))
    million_process = selected(records, "scale", size=1_000_000, mode="multiprocessing")
    million_dask = selected(records, "scale", size=1_000_000, mode="distributed")
    seq_time = baseline(records, 1_000_000)
    process_time = average(million_process, "elapsed_s")
    dask_time = average(million_dask, "elapsed_s")
    if seq_time and process_time and dask_time:
        report.add("Sequential execution was fastest through 100,000 points. At one million points, "
                   f"multiprocessing took {number(process_time)} s versus {number(seq_time)} s sequentially. "
                   f"Dask took {number(dask_time)} s and used {number(average(million_dask, 'peak_memory_mb'), 1)} "
                   "MiB on average at its sampled peak.")
    transfer = average(million_dask, "metrics", "communication_s")
    report.add("Driver time measures submission and result collection. Compute sums worker kernel durations across "
               f"workers. Dask recorded {number(transfer, 4)} s of worker dependency transfers at one million "
               "points. This measure excludes client traffic, and transfer intervals can overlap.", "small")


def scaling_page(report, records):
    report.page("Results / chart 2", "Speedup and parallel efficiency", "Worker scaling at one million points")
    runs_by_mode = {mode: {count: selected(records, "scale" if count == 2 else "workers", size=1_000_000,
                                         mode=mode, workers=count) for count in (1, 2, 4)} for mode in MODES[1:]}
    reference = baseline(records, 1_000_000)
    figure, panels = plt.subplots(1, 2, figsize=(6.69, 2.15), layout="constrained")
    for axes in panels:
        axes_style(axes)
        axes.set_xticks([1, 2, 4])
        axes.set_xlabel("Workers")
    panels[0].set_ylabel("Speedup")
    panels[0].plot((1, 2, 4), (1, 2, 4), linestyle="dashed", color=MUTED, linewidth=1, label="Ideal")
    panels[1].set_ylabel("Parallel efficiency")
    panels[1].axhline(1, linestyle="dashed", color=MUTED, linewidth=1)
    panels[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    rows = []
    for mode, color in zip(MODES[1:], SERIES):
        points = []
        for count, runs in runs_by_mode[mode].items():
            speed, efficiency = speed_efficiency(reference, runs, count)
            if speed is not None:
                points.append((count, speed, efficiency))
            rows.append((MODENAME[mode], count, number(average(runs, "elapsed_s")), number(speed), pct(efficiency, 1),
                         number(average(runs, "peak_memory_mb"), 1), pct(average_measure(runs, utilization), 1)))
        if points:
            x, speeds, efficiencies = zip(*points)
            panels[0].plot(x, speeds, marker="o", color=color, label=MODENAME[mode], linewidth=1.8)
            panels[1].plot(x, efficiencies, marker="o", color=color, linewidth=1.8)
    panels[0].legend(frameon=False, loc="upper left", fontsize=7.2, labelcolor=INK)
    report.figure(figure, 54.5)
    report.table(["Mode", "Workers", "Wall (s)", "Speedup", "Efficiency", "Peak MiB", "Busy fraction"], rows,
                 [38, 20, 21, 20, 24, 21, 26], numeric=(1, 2, 3, 4, 5, 6))
    rows = []
    for size in SIZES:
        values = []
        for mode in MODES[1:]:
            groups = selected(records, "scale", size=size, mode=mode)
            speed, efficiency = speed_efficiency(baseline(records, size), groups, 2)
            values.extend((number(speed, 3), pct(efficiency, 1)))
        rows.append((f"{size:,}", *values))
    report.add("Scaling across dataset sizes with two workers", "heading")
    report.table(["Points", "Process speedup", "Process efficiency", "Dask speedup", "Dask efficiency"], rows,
                 [30, 36, 38, 31, 35], numeric=(1, 2, 3, 4))
    process_runs = runs_by_mode["multiprocessing"][4]
    process_speed, process_efficiency = speed_efficiency(reference, process_runs, 4)
    if process_speed is not None:
        report.add(f"Four multiprocessing workers reached {number(process_speed, 2)}x speedup and "
                   f"{pct(process_efficiency, 1)} efficiency. Two workers gave the lowest Dask mean, "
                   "and all Dask runs at this input size took longer than the sequential run.")
    report.add("Speedup divides the matching sequential mean by the parallel mean. Efficiency divides speedup by "
               "worker count. Busy fraction divides total timed computation by wall time multiplied by worker count.",
               "small")


def quality_page(report, records):
    report.page("Results / clustering quality", "Cluster count and convergence")
    report.add("The cluster-count runs use the same 100,000 generated points. Inertia is the sum of squared "
               "distances from each point to its final center.")
    rows = []
    for count in (3, 4, 7):
        group = "scale" if count == 4 else "clusters"
        data = selected(records, group, size=100_000, clusters=count)
        times = [number(average(selected(data, group, mode=mode), "elapsed_s")) for mode in MODES]
        converged = average(data, "result", "converged")
        rows.append((count, *times, number(average(data, "result", "iterations"), 1),
                     "n/a" if converged is None else "Yes" if converged == 1 else "No" if converged == 0 else "Mixed",
                     number(average(data, "result", "inertia"), 2)))
    report.table(["K", "Seq. (s)", "Process (s)", "Dask (s)", "Iterations", "Converged", "Inertia"], rows,
                 [12, 25, 27, 24, 25, 25, 32], numeric=(0, 1, 2, 3, 4, 6))
    low = average(selected(records, "clusters", size=100_000, clusters=3), "result", "inertia")
    high = average(selected(records, "clusters", size=100_000, clusters=7), "result", "inertia")
    if low and high is not None:
        report.add(f"Moving from K = 3 to K = 7 reduced inertia by {pct(1 - high / low, 1)}. K = 3 reached "
                   "the tolerance in 9 iterations. K = 7 reached the 100-iteration limit with centers still "
                   "moving beyond the tolerance.")
    data = selected(records, "scale", mode="sequential")
    rows = [(f"{size:,}", number(average(selected(data, "scale", size=size), "result", "iterations"), 1),
             number(average(selected(data, "scale", size=size), "result", "mean_squared_distance"), 4)) for size in SIZES]
    report.add("Quality across dataset sizes, K = 4", "heading")
    report.table(["Points", "Iterations", "Mean squared distance"], rows, [50, 50, 70], numeric=(1, 2))
    report.add("Published order-delivery data", "heading")
    delivery = selected(records, "delivery")
    if delivery:
        rows = []
        for mode in MODES:
            runs = selected(delivery, "delivery", mode=mode)
            rows.append((MODENAME[mode], number(average(runs, "elapsed_s")), number(average(runs, "peak_memory_mb"), 1),
                         number(average(runs, "result", "iterations"), 1), number(average(runs, "result", "inertia"), 2)))
        report.table(["Mode", "Wall (s)", "Peak MiB", "Iterations", "Inertia (km squared)"], rows,
                     [45, 27, 29, 29, 40], numeric=(1, 2, 3, 4))
        report.add("The data contain simulated orders from Egypt. The conversion maps latitude and longitude to "
                   "kilometers north and east of 30 degrees N, 31 degrees E and keeps repeated locations. "
                   "All modes reached the same result in 41 iterations.")
        report.add("Waddah Ali, Order Delivery Dataset v1, Kaggle, CC BY-SA 4.0", "small")
        report.add("kaggle.com/datasets/waddahali/order-delivery-dataset", "small")
    else:
        report.add("Published dataset measurements are unavailable in the supplied evidence.")


def chunk_page(report, records):
    report.page("Results / chart 3", "Chunk size and overhead", "100,000 points on two Dask workers with guided scheduling")
    groups = [selected(records, "chunks", chunk_size=size) for size in CHUNKS]
    figure, axes = plt.subplots(figsize=(6.69, 2.25), layout="constrained")
    axes_style(axes)
    for label, metric, color in (("Total time", lambda run: run["elapsed_s"], SERIES[0]),
                                  ("Driver dispatch + collection", driver_time, SERIES[1]),
                                  ("Timed worker compute", lambda run: run["metrics"]["task_time_s"], SERIES[2])):
        points = [(size, average_measure(runs, metric)) for size, runs in zip(CHUNKS, groups)]
        points = [(x, y) for x, y in points if y is not None and y > 0]
        if points:
            axes.plot(*zip(*points), color=color, marker="o", markersize=4.5, linewidth=1.8, label=label)
    axes.set(xscale="log", yscale="log", xlabel="Points per chunk", ylabel="Mean seconds")
    axes.set_xticks(CHUNKS, labels=[f"{size:,}" for size in CHUNKS])
    axes.minorticks_off()
    axes.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=7.8)
    report.figure(figure, 57)
    rows = []
    for chunk, runs in zip(CHUNKS, groups):
        rows.append((f"{chunk:,}", number(average(runs, "metrics", "completed_tasks"), 0),
                     number(average(runs, "elapsed_s")), number(average_measure(runs, driver_time), 4),
                     number(average(runs, "metrics", "communication_s"), 4),
                     number(average(runs, "peak_memory_mb"), 1), pct(average_measure(runs, utilization), 1)))
    report.table(["Chunk", "Tasks", "Wall (s)", "Driver (s)", "Transfers (s)", "Peak MiB", "Busy fraction"],
                 rows, [22, 20, 24, 26, 28, 23, 27], numeric=(1, 2, 3, 4, 5, 6))
    smallest = average(groups[0], "elapsed_s")
    fastest = [(average(runs, "elapsed_s"), size) for runs, size in zip(groups, CHUNKS) if runs]
    if fastest and smallest:
        seconds, chunk = min(fastest)
        larger_runs = selected(records, "chunks", chunk_size=chunk)
        report.add(f"Changing the chunk size from {CHUNKS[0]:,} to {chunk:,} cut wall time from "
                   f"{number(smallest)} s to {number(seconds)} s and driver time from "
                   f"{number(average_measure(groups[0], driver_time), 4)} s to "
                   f"{number(average_measure(larger_runs, driver_time), 4)} s. Larger chunks reduced the "
                   "number of tasks and left fewer opportunities for the scheduler to redistribute work.")
    report.add("The task count covers all assignment and scoring passes. Driver work, worker computation and "
               "transfers can overlap.", "small")


def schedule_page(report, records, balance):
    report.page("Analysis / chart 4", "Scheduling and load balance")
    report.add("Static gives each worker a contiguous block of chunks. Dynamic hands out one chunk at a time. "
               "Guided starts with larger batches, then reduces the batch size as the queue empties.")
    rows = []
    times = {}
    for policy in POLICIES:
        runs = selected(records, "schedule", scheduling=policy)
        times[policy] = average(runs, "elapsed_s")
        rows.append((policy.title(), number(times[policy]), number(average_measure(runs, driver_time), 4),
                     number(average(runs, "peak_memory_mb"), 1), pct(average_measure(runs, utilization), 1),
                     pct(average_measure(runs, busiest_share), 1)))
    report.table(["Policy", "Wall (s)", "Driver (s)", "Peak MiB", "Busy fraction", "Busiest share"], rows,
                 [30, 26, 28, 25, 31, 30], numeric=(1, 2, 3, 4, 5))
    report.add("The full runs use four multiprocessing workers and one million points in 25,000-point chunks. "
               "Busiest share is the fraction of total compute time spent by the busiest worker.", "small")
    if all(times.values()):
        report.add(f"On equal-sized chunks, dynamic averaged {number(times['dynamic'])} s and guided "
                   f"{number(times['guided'])} s. All three policies split compute time roughly evenly.", "small")
    if balance:
        balance_comparison(report, balance)


def balance_comparison(report, evidence):
    report.add("Worker timeline with uneven chunk sizes", "heading")
    report.add("This assignment stage holds the centers fixed and gives four multiprocessing workers eight "
               "200,000-point chunks followed by 24 chunks of 200 points.", "small")
    candidates = {}
    busiest = {}
    rows = []
    for policy in POLICIES:
        trials = [record for record in evidence if record["policy"] == policy]
        if trials:
            mean = average(trials, "elapsed_s")
            candidates[policy] = min(trials, key=lambda record: abs(record["elapsed_s"] - mean))
            shares = []
            for trial in trials:
                busy = [worker["busy_s"] for worker in trial["workers"].values()]
                shares.append(max(busy) / sum(busy))
            busiest[policy] = fmean(shares)
            rows.append((policy.title(), len(trials), number(mean), pct(busiest[policy], 1)))
    report.table(["Policy", "Runs", "Wall (s)", "Busiest share"], rows,
                 [60, 32, 39, 39], numeric=(1, 2, 3))
    plot_balance(report, candidates)
    if "static" in busiest and "dynamic" in busiest:
        report.add(f"Static assigned all eight large chunks to one worker, which accounted for "
                   f"{pct(busiest['static'], 1)} of compute time. Dynamic spread these chunks across the "
                   f"four workers and brought the busiest share to {pct(busiest['dynamic'], 1)}.")


def plot_balance(report, candidates):
    figure, panels = plt.subplots(2, 1, figsize=(6.69, 2.45), layout="constrained", sharex=True)
    for axes, policy in zip(panels, ("static", "dynamic")):
        record = candidates.get(policy, {})
        timeline = record.get("metrics", record).get("timeline", [])
        workers = sorted({task["worker"] for task in timeline})
        axes_style(axes)
        axes.set_yticks(range(len(workers)), labels=[f"Worker {i + 1}" for i in range(len(workers))])
        axes.set_title(policy.title(), loc="left", fontsize=9, fontweight="bold", color=INK)
        label_width = max((task["end_s"] for task in timeline), default=0) * .045
        for index, worker in enumerate(workers):
            for task in (item for item in timeline if item["worker"] == worker):
                start, duration = task["start_s"], task["end_s"] - task["start_s"]
                axes.broken_barh([(start, duration)], (index - .28, .56), facecolors=SERIES[index % len(SERIES)])
                if duration > label_width:
                    axes.text(start + duration / 2, index, str(task["task"]), color="white", fontsize=6.5,
                              va="center", ha="center", fontweight="bold")
        axes.set_ylim(-.55, max(len(workers) - .45, .55))
        axes.invert_yaxis()
    panels[-1].set_xlabel("Seconds from runtime entry")
    panels[-1].set_xlim(left=0)
    report.figure(figure, 62)
    report.add("The bars show timed computation. Numbers identify chunks. Each row has its own worker, "
               "and each panel shows the trial nearest that policy's mean wall time.", "small")


def recovery_page(report, recovery):
    report.page("Analysis / reliability", "Dask worker failure and recovery")
    if not recovery:
        report.add("Recovery evidence is unavailable in the supplied evidence files.")
        return
    cfg = recovery["config"]
    trials = recovery.get("trials", [])
    if not trials:
        return
    report.add(f"The recovery test used {cfg['size']:,} points, K = {cfg['clusters']}, {cfg['workers']} local "
               f"Dask workers and static scheduling. The driver requested a worker restart while an assignment "
               "batch was in progress.")
    matches = sum(trial["results_match"] for trial in trials)
    clean = average(trials, "reference", "elapsed_s")
    restarted = average(trials, "recovery", "elapsed_s")
    report.add(f"Clean runs averaged {number(clean)} s. Runs with a restart averaged {number(restarted)} s, "
               f"and {matches} of {len(trials)} matched their clean results exactly.")
    report.table(["Trial", "Clean (s)", "Restart (s)", "Interrupted", "Replayed", "Result"], [
        (i, number(trial["reference"]["elapsed_s"]), number(trial["recovery"]["elapsed_s"]),
         trial["task_counts"]["interrupted_tasks"], trial["task_counts"]["recovered_tasks"],
         "Match" if trial["results_match"] else "Mismatch") for i, trial in enumerate(trials, 1)],
        [23, 30, 30, 30, 30, 27], numeric=(1, 2, 3, 4))
    labels = {"failure_requested": "Restart requested", "failure_injected": "Selected worker interrupted",
              "worker_lost": "Worker loss detected", "tasks_rescheduled": "Unfinished work requeued",
              "worker_restarted": "Replacement worker became available", "tasks_recovered": "Retried work completed"}
    events = trials[0]["events"]
    report.add("Events from trial 1", "heading")
    report.table(["Since start (s)", "Live Monitor event", "Tasks"], [
        (number(event.get("elapsed_s")), labels.get(event["kind"], event["kind"].replace("_", " ").title()),
         event.get("tasks", "")) for event in events], [39, 105, 26], numeric=(2,))
    failed = sum(trial["task_counts"]["failed_tasks"] for trial in trials)
    report.add(f"In each trial the surviving worker replayed the unfinished chunks before the Dask nanny "
               f"brought up a replacement. The driver kept the results it had collected and combined one "
               f"result per chunk. The tests recorded {failed} permanent task failures.")
    if trials[0].get("result_sha256"):
        report.add("Recovered result SHA-256", "small")
        report.add(trials[0]["result_sha256"], "code")


def test_page(report, records, checks, recovery):
    report.page("Testing", "Correctness and boundary cases")
    matching, comparable = verify_comparisons(records)
    report.add(f"All three modes returned exactly matching results in {matching} of {comparable} comparable "
               "benchmark configurations. The comparison checks every result field, including centers, "
               "iteration count, inertia and cluster sizes.")
    rows = []
    for case in checks.get("tests", checks.get("checks", [])):
        rows.append((case.get("name", case.get("test", "Check")),
                     case.get("detail", case.get("details", case.get("evidence", ""))),
                     case.get("status", "Pass" if case.get("passed") else "Fail")))
    if recovery:
        trials = recovery.get("trials", [])
        matched = sum(trial["results_match"] for trial in trials)
        rows.append(("Worker restart", f"{matched}/{len(trials)} restarted runs matched the clean K-Means result.",
                     "Pass" if trials and matched == len(trials) else "Fail"))
    report.table(["Test", "Input and observed result", "Status"], rows, [46, 103, 21])
    report.add("The four small cases compare the application's centers with scikit-learn Lloyd K-Means using the "
               "same starting centers. The check requires every center coordinate to differ by less than 1e-8.",
               "small")


def conclusion(report, records):
    report.page("Conclusion", "Where parallel execution helps")
    process = selected(records, "workers", mode="multiprocessing", workers=4)
    dask = selected(records, "workers", mode="distributed", workers=4)
    process_time = average(process, "elapsed_s")
    dask_time = average(dask, "elapsed_s")
    if process_time and dask_time:
        report.add("For the fixed K = 4 scale study, sequential execution gave the shortest times at 10,000 "
                   f"and 100,000 points. At one million points with four workers, multiprocessing averaged "
                   f"{number(process_time)} s and local Dask averaged {number(dask_time)} s.")
    report.add("The workload matters as much as the point count. The cluster-count study increased the number "
               "of assignment passes and changed the time per pass. Coarser chunks reduced time spent dispatching "
               "and collecting work, while the uneven-chunk test showed why some workloads benefit from dynamic scheduling.")
    report.add("The timings cover one Windows host. The recovery test restarted one local Dask worker while the "
               "driver, scheduler and another worker remained available.")
    report.add("Reproduce the study", "heading")
    for line in (".venv/Scripts/Activate.ps1", "python main.py",
                 "python -m experiments.kmeans_study --output experiments/new-runs.jsonl",
                 "python -m experiments.kmeans_checks --measurements experiments/new-runs.jsonl",
                 "python -m experiments.kmeans_balance", "python -m experiments.kmeans_recovery",
                 "python -m experiments.final_report --measurements experiments/new-runs.jsonl"):
        report.add(line, "code")
    report.story.append(Spacer(1, 2 * mm))
    report.table(["Artifact", "Evidence"], [
        ("experiments/kmeans-results.jsonl", "Raw end-to-end benchmark observations and metrics."),
        ("experiments/kmeans-checks.json", "Reference-model and boundary-case checks."),
        ("experiments/kmeans-recovery.json", "Clean and injected runs with replay evidence."),
        ("experiments/kmeans-balance.json", "Separate assignment-stage imbalance and worker timelines."),
        ("LATEST EDIT OF THE PROJECT .pdf", "Revised final project brief, especially sections 3 and 6 to 10."),
    ], [75, 95])


def study_cases(records):
    groups = defaultdict(list)
    for run in records:
        groups[(run["group"], json.dumps(run["config"], sort_keys=True))].append(run)
    order = ("scale", "clusters", "workers", "chunks", "schedule", "delivery")
    return sorted(groups.values(), key=lambda runs: (
        order.index(runs[0]["group"]), runs[0]["config"]["size"], runs[0]["config"]["clusters"],
        runs[0]["config"]["chunk_size"], POLICIES.index(runs[0]["config"]["scheduling"]),
        MODES.index(runs[0]["config"]["mode"]), workers_for(runs[0]),
    ))


def case_label(run):
    config = run["config"]
    match run["group"]:
        case "scale":
            return f"Scale {config['size']:,}"
        case "clusters":
            return f"Clusters K = {config['clusters']}"
        case "workers":
            return "Workers at 1,000,000"
        case "chunks":
            return f"Chunk {config['chunk_size']:,}"
        case "schedule":
            return config["scheduling"].title() + " scheduling"
        case "delivery":
            return "Delivery upload"
    raise ValueError(f"Unrecognized benchmark group {run['group']}")


def matched_input(run):
    config = run["config"]
    return (run["result"]["points"], config["clusters"], config["seed"], config.get("data_sha256"),
            config["max_iter"], config["tolerance"])


def appendices(report, records):
    report.page("Appendix A", "Timing and resources by case")
    sequential = defaultdict(list)
    for run in records:
        if run["config"]["mode"] == "sequential":
            sequential[matched_input(run)].append(run)
    cases = study_cases(records)
    resources, overhead = [], []
    for trials in cases:
        sample = trials[0]
        count = workers_for(sample)
        mode = MODENAME[sample["config"]["mode"]]
        label = case_label(sample)
        time = average(trials, "elapsed_s")
        reference = average(sequential[matched_input(sample)], "elapsed_s")
        speed, efficiency = speed_efficiency(reference, trials, count)
        resources.append((label, mode, count, number(time), number(speed), pct(efficiency, 1),
                          number(average(trials, "peak_memory_mb"), 1),
                          number(average(trials, "metrics", "mean_host_cpu_percent"), 1)))
        overhead.append((label, mode, count, number(average_measure(trials, driver_time), 4),
                         number(average(trials, "metrics", "task_time_s"), 4),
                         number(average(trials, "metrics", "communication_s"), 4),
                         number(average(trials, "metrics", "average_task_s"), 5)))
    report.table(["Study case", "Mode", "n", "Wall (s)", "Speed", "Eff.", "RSS MiB", "CPU %"],
                 resources, [41, 33, 15, 17, 17, 17, 16, 14], numeric=(2, 3, 4, 5, 6, 7), padding=3.4)
    report.add("The n column gives the worker count. Speedup and efficiency use the sequential baseline for the "
               "same data and K. CPU averages the available host-load readings. An n/a entry marks a missing sample.",
               "small")
    report.page("Appendix B", "Overhead and compute by case")
    report.table(["Study case", "Mode", "n", "Driver (s)", "Compute (s)", "Transfer (s)", "Task (s)"],
                 overhead, [42, 32, 16, 20, 21, 20, 19], numeric=(2, 3, 4, 5, 6), padding=3.4)
    report.add("The Task column gives the mean task duration within each run, averaged across the repetitions. "
               "The Transfer column uses Dask's worker dependency events.", "small")


def read_object(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=EVIDENCE / "kmeans-results.jsonl")
    parser.add_argument("--checks", type=Path, default=EVIDENCE / "kmeans-checks.json")
    parser.add_argument("--recovery", type=Path, default=EVIDENCE / "kmeans-recovery.json")
    parser.add_argument("--balance", type=Path, default=EVIDENCE / "kmeans-balance.json")
    parser.add_argument("--member", action="append", default=[], help="Name and optional student ID, one flag per member")
    parser.add_argument("--output", type=Path, default=ROOT / "Final Report.pdf")
    args = parser.parse_args()
    records = [record for record in read_jsonl(args.measurements) if record["status"] == "completed"]
    if not records:
        parser.error("the measurements file must contain completed records")
    checks, recovery, balance = (read_object(path) for path in (args.checks, args.recovery, args.balance))
    report = Report()
    cover(report, records, args.member)
    design(report)
    setup(report, records)
    scale_page(report, records)
    scaling_page(report, records)
    quality_page(report, records)
    chunk_page(report, records)
    schedule_page(report, records, balance)
    recovery_page(report, recovery)
    test_page(report, records, checks, recovery)
    conclusion(report, records)
    appendices(report, records)
    report.write(args.output)
    print(args.output)


if __name__ == "__main__":
    main()


