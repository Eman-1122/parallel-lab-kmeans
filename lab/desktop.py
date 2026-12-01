import json
import os
import queue
import sqlite3
import tempfile
import threading
import time
import tkinter as tk
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import psutil
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from lab.desktop_charts import (
    MODE_NAMES, create_figure, draw_performance, draw_timeline,
    timeline_balance_summary, timeline_task, worker_rows, worker_seconds,
)
from lab.experiment import DEFAULTS, Experiment, export_csv, export_pdf, load_history, load_study, workload_key


TITLE = "Parallel Lab"
BACKGROUND = "#EFF3F2"
SURFACE = "#FFFFFF"
INK = "#142831"
MUTED = "#405963"
BORDER = "#D6E0DE"
NAV = "#142B36"
NAV_HOVER = "#233F4B"
NAV_ACTIVE = "#244854"
NAV_TEXT = "#CADBDF"
TEAL = "#006E62"
LIGHT_TEAL = "#DCEFEA"
FONT = "Segoe UI"

PROBLEM = "K-Means Clustering"
PAGES = (("config", "Configure & Run"), ("monitor", "Live Monitor"), ("results", "Results"))
SCHEDULE_NAMES = {"dynamic": "Dynamic", "static": "Static", "guided": "Guided"}
RUN_SOURCES = ("My runs", "Recorded study")
FIELDS = {
    "size": ("Number of points", int, "Numerical points generated from the random seed."),
    "workers": ("Workers", int, "Local processes or Dask workers. Sequential mode uses one."),
    "chunk_size": ("Chunk size", int, "Try 100, 1,000, 10,000 or 50,000 items per task."),
    "seed": ("Random seed", int, "Reuse a seed to compare modes on the same synthetic data."),
    "repetitions": ("Repetitions", int, "Each repetition creates a separate history entry."),
    "clusters": ("Clusters", int, "Number of groups to find."),
    "max_iter": ("Max iterations", int, "Upper limit on centroid updates."),
    "tolerance": ("Tolerance", float, "Convergence threshold for early stopping."),
    "scheduler_address": ("Dask scheduler address", str, "Leave empty to start a local cluster."),
}
RUN_COLUMNS = (
    ("run", "Started", 105), ("data", "Dataset", 165), ("clusters", "K", 45), ("mode", "Mode", 100),
    ("workers", "Workers", 67), ("chunks", "Chunk size", 82), ("runtime", "Time", 83), ("status", "Status", 92),
)


def _stamp(record):
    value = record.get("started")
    try:
        if isinstance(value, (float, int)):
            return datetime.fromtimestamp(value).strftime("%d %b %H:%M")
        return datetime.fromisoformat(value).astimezone().strftime("%d %b %H:%M")
    except (TypeError, ValueError, OverflowError):
        return str(value or "Unknown")


def _format(value, suffix="", decimals=2):
    return "—" if value is None else f"{value:,.{decimals}f}{suffix}"


def _dataset_name(record):
    cfg = record.get("config", {})
    if cfg.get("data_path"):
        return Path(cfg["data_path"]).name
    size = cfg.get("size")
    return f"{size:,} synthetic points" if size is not None else "Synthetic points"


def _result_value(value):
    if isinstance(value, float):
        return f"{value:,.6g}"
    if isinstance(value, (list, tuple)) and len(value) > 12:
        return f"{json.dumps(value[:12], default=str)}  ({len(value):,} values)"
    if isinstance(value, dict) and len(value) > 12:
        preview = dict(list(value.items())[:12])
        return f"{json.dumps(preview, default=str)}  ({len(value):,} entries)"
    return json.dumps(value, ensure_ascii=False, default=str)


class LabApp:
    def __init__(self, root):
        self.root = root
        self.root.title(TITLE)
        self.root.configure(background=BACKGROUND)
        width = min(1260, root.winfo_screenwidth() - 64)
        height = min(850, root.winfo_screenheight() - 100)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(width, 790), min(height, 530))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self._styles()
        self.events = queue.Queue()
        self.active = None
        self.experiment = None
        self.active_config = {}
        self.metrics = {}
        self.log = []
        self.latest_result = None
        self.run_status = "Ready"
        self.closing = False
        self.exporting = False
        self.records = []
        self.history_error = None
        self.study = None
        self.study_error = None
        self.loading_study = False
        self.selection = {source: [] for source in RUN_SOURCES}
        self.results_tab = 0
        self.performance_workload = None
        self.performance_policy = None
        self.performance_chunk = None
        self.performance_workers = None
        self.timeline_run_id = None
        self.current_page = None
        self.vars = {key: tk.StringVar(root, value=str(value if value is not None else ""))
                     for key, value in DEFAULTS.items()}
        self.data_source = tk.StringVar(root, value="Synthetic dataset")
        self.local_cpu_count = os.cpu_count() or 1
        self.logical_ram = psutil.virtual_memory().total / 1024**3
        self._load_records()
        self.results_source = tk.StringVar(root, value=RUN_SOURCES[0 if self.records else 1])
        self._shell()
        self.show("config")
        self.root.after(100, self._drain_events)

    def _styles(self):
        s = self.style
        s.configure(".", font=(FONT, 10), foreground=INK, background=BACKGROUND)
        s.configure("TFrame", background=BACKGROUND)
        s.configure("Card.TFrame", background=SURFACE, borderwidth=1, relief="solid",
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        s.configure("Surface.TFrame", background=SURFACE)
        s.configure("TLabel", background=BACKGROUND, foreground=INK)
        s.configure("Surface.TLabel", background=SURFACE)
        s.configure("Title.TLabel", font=(FONT, 29, "bold"), foreground=INK)
        s.configure("Subtitle.TLabel", foreground=MUTED, font=(FONT, 11))
        s.configure("Section.TLabel", font=(FONT, 13, "bold"), background=SURFACE)
        s.configure("CardLabel.TLabel", font=(FONT, 10, "bold"), background=SURFACE)
        s.configure("CardBody.TLabel", foreground=MUTED, background=SURFACE)
        s.configure("Metric.TLabel", font=(FONT, 22, "bold"), background=SURFACE)
        s.configure("TButton", background=SURFACE, foreground=INK, padding=(12, 8),
                    bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE)
        s.map("TButton", background=[("active", LIGHT_TEAL), ("disabled", "#E7EDEB")],
              foreground=[("disabled", "#576A70")], bordercolor=[("focus", TEAL)])
        s.configure("Primary.TButton", background=TEAL, foreground=SURFACE, padding=(14, 9),
                    bordercolor=TEAL, lightcolor=TEAL, darkcolor=TEAL, font=(FONT, 10, "bold"))
        s.map("Primary.TButton", background=[("active", "#00594E"), ("disabled", "#D4E3DF")],
              foreground=[("disabled", "#47635E")], bordercolor=[("focus", INK)])
        s.configure("TEntry", padding=7, fieldbackground=SURFACE, bordercolor=BORDER)
        s.configure("TCombobox", padding=6, fieldbackground=SURFACE, bordercolor=BORDER,
                    lightcolor=SURFACE, darkcolor=SURFACE, arrowcolor=TEAL)
        s.map("TCombobox", fieldbackground=[("readonly", SURFACE), ("disabled", BACKGROUND)],
              bordercolor=[("focus", TEAL)])
        s.map("TEntry", bordercolor=[("focus", TEAL)], fieldbackground=[("disabled", BACKGROUND)])
        s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=INK,
                    rowheight=30, borderwidth=0)
        s.configure("Treeview.Heading", background="#ECF2F0", foreground=INK,
                    font=(FONT, 9, "bold"), relief="flat", padding=(4, 7))
        s.map("Treeview", background=[("selected", "#CDE7E0")], foreground=[("selected", INK)])
        s.configure("Horizontal.TProgressbar", bordercolor=BORDER, troughcolor="#E4EBE9",
                    background=TEAL, lightcolor=TEAL, darkcolor=TEAL, thickness=12)
        s.configure("TScrollbar", background="#D9E4E1", troughcolor=BACKGROUND, bordercolor=BACKGROUND,
                    arrowcolor=MUTED, gripcount=0, lightcolor="#D9E4E1", darkcolor="#D9E4E1", width=12)
        s.map("TScrollbar", background=[("active", "#BBCDC8"), ("pressed", "#A6C1BA")])
        s.configure("TNotebook", background=SURFACE, borderwidth=0, bordercolor=BORDER)
        s.configure("TNotebook.Tab", padding=(14, 8), background=BACKGROUND, foreground=MUTED,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        s.map("TNotebook.Tab", background=[("selected", LIGHT_TEAL)], foreground=[("selected", INK)])

    def _shell(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        rail = tk.Frame(self.root, background=NAV, width=196)
        rail.grid(row=0, column=0, sticky="nsew")
        rail.grid_propagate(False)
        rail.columnconfigure(0, weight=1)
        tk.Label(rail, text=TITLE, font=(FONT, 21, "bold"), foreground=SURFACE,
                 background=NAV, anchor="w").grid(row=0, column=0, sticky="ew", padx=20, pady=(24, 2))
        tk.Label(rail, text=PROBLEM, font=(FONT, 9), foreground="#9DBDC4",
                 background=NAV, anchor="w").grid(row=1, column=0, sticky="ew", padx=21, pady=(0, 23))
        self.nav_buttons = {}
        for index, (key, name) in enumerate(PAGES, start=2):
            button = tk.Button(rail, text=name, anchor="w", font=(FONT, 10, "bold"),
                               command=lambda page=key: self.show(page), background=NAV,
                               foreground=NAV_TEXT, activebackground=NAV_HOVER, activeforeground=SURFACE,
                               highlightbackground=NAV, highlightcolor="#69D5C0", highlightthickness=1,
                               relief="flat", borderwidth=0, padx=12, pady=8)
            button.grid(row=index, column=0, sticky="ew", padx=11, pady=2)
            self.nav_buttons[key] = button
        rail.rowconfigure(5, weight=1)
        self.rail_status = tk.StringVar(self.root, value="Ready for a run")
        tk.Label(rail, textvariable=self.rail_status, font=(FONT, 9), foreground="#AAE6D7",
                 anchor="w", background=NAV).grid(row=6, column=0, sticky="ew", padx=20, pady=(8, 18))
        tk.Label(rail, text=f"{self.local_cpu_count} logical cores · {self.logical_ram:.1f} GiB RAM",
                 font=(FONT, 8), foreground="#9DBDC4", anchor="w", background=NAV).grid(
            row=5, column=0, sticky="sew", padx=20)

        workspace = ttk.Frame(self.root)
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(workspace, background=BACKGROUND, borderwidth=0, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(workspace, orient="vertical", command=self.canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.sheet = ttk.Frame(self.canvas, padding=(26, 22, 26, 28))
        self.sheet.columnconfigure(0, weight=1)
        self.sheet_window = self.canvas.create_window((0, 0), window=self.sheet, anchor="nw")
        self.sheet.bind("<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.sheet_window, width=event.width))
        self.root.bind_all("<MouseWheel>", self._scroll, add=True)
        self.root.bind_all("<Button-4>", self._scroll, add=True)
        self.root.bind_all("<Button-5>", self._scroll, add=True)
        self.root.bind_all("<FocusIn>", self._scroll_to_focused_widget, add=True)

    def _scroll(self, event):
        if event.widget.winfo_toplevel() is not self.root or isinstance(event.widget, (tk.Text, ttk.Treeview, ttk.Combobox)):
            return
        if self.canvas.yview() == (0.0, 1.0):
            return
        direction = -1 if event.num == 4 or (event.num != 5 and event.delta > 0) else 1
        self.canvas.yview_scroll(direction * max(1, abs(event.delta) // 120), "units")

    def _scroll_to_focused_widget(self, event):
        if not str(event.widget).startswith(f"{self.sheet}."):
            return
        region = self.canvas.bbox(self.sheet_window)
        if region is None or region[3] <= self.canvas.winfo_height():
            return
        y = event.widget.winfo_rooty() - self.canvas.winfo_rooty()
        bottom = y + min(event.widget.winfo_height(), 36)
        if y < 0:
            self.canvas.yview_moveto((self.canvas.canvasy(y) - 14) / region[3])
        elif bottom > self.canvas.winfo_height():
            self.canvas.yview_moveto((self.canvas.canvasy(bottom) - self.canvas.winfo_height() + 14) / region[3])

    def _load_records(self):
        try:
            self.records = [record for record in load_history() if record.get("config", {}).get("algorithm") == "kmeans"]
            self.history_error = None
        except (OSError, ValueError, sqlite3.Error) as error:
            self.history_error = str(error)

    def show(self, page):
        if self.current_page == page:
            return
        self.current_page = page
        for child in self.sheet.winfo_children():
            child.destroy()
        for key, button in self.nav_buttons.items():
            button.configure(background=NAV_ACTIVE if key == page else NAV,
                             foreground=SURFACE if key == page else NAV_TEXT)
        getattr(self, f"_{page}_page")()
        self.canvas.yview_moveto(0)

    def _heading(self, title, subtitle):
        header = ttk.Frame(self.sheet)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 19))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text=title, style="Title.TLabel").grid(row=0, column=0, sticky="w")
        description = ttk.Label(header, text=subtitle, style="Subtitle.TLabel", wraplength=550)
        description.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        return header

    @staticmethod
    def _button(parent, label, command, primary=False):
        return ttk.Button(parent, text=label, command=command, style="Primary.TButton" if primary else "TButton")

    @staticmethod
    def _card(parent, padding=16):
        return ttk.Frame(parent, padding=padding, style="Card.TFrame")

    @staticmethod
    def _surface(parent):
        return ttk.Frame(parent, style="Surface.TFrame")

    @staticmethod
    def _label(parent, text, style="CardBody.TLabel", **options):
        return ttk.Label(parent, text=text, style=style, **options)

    @staticmethod
    def _table(parent, columns, rows=6, select="browse"):
        frame = ttk.Frame(parent, style="Surface.TFrame")
        frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=[key for key, _, _ in columns], show="headings",
                            height=rows, selectmode=select)
        for key, label, width in columns:
            tree.heading(key, text=label, anchor="w")
            tree.column(key, width=width, minwidth=min(64, width), anchor="w")
        tree.tag_configure("stripe", background="#F5F8F7")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        return frame, tree

    @staticmethod
    def _fill_runs(tree, records):
        tree.delete(*tree.get_children())
        for index, record in enumerate(records):
            config = record.get("config", {})
            mode = config.get("mode")
            worker_count = 1 if mode == "sequential" else config.get("workers", "—")
            tree.insert("", "end", iid=str(record["id"]), tags=("stripe",) if index % 2 else (), values=(
                _stamp(record), _dataset_name(record), config.get("clusters", "—"),
                MODE_NAMES.get(mode, "Unknown"), worker_count, config.get("chunk_size", "—"),
                _format(record.get("elapsed_s"), " s", 3), str(record.get("status", "Unknown")).capitalize(),
            ))

    def _metric_grid(self, parent, cards, columns):
        grid = ttk.Frame(parent)
        result = {}
        for col in range(columns):
            grid.columnconfigure(col, weight=1, uniform="metric")
        for index, (key, title, value) in enumerate(cards):
            row, col = divmod(index, columns)
            card = self._card(grid, (13, 10))
            card.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0 if col == columns - 1 else 5),
                      pady=(0 if row == 0 else 9, 0))
            self._label(card, title, "CardLabel.TLabel").pack(anchor="w")
            result[key] = self._label(card, value, "Metric.TLabel")
            result[key].pack(anchor="w", pady=(1, 0))
        return grid, result

    def _config_page(self):
        heading = self._heading("Configure & Run", "Group numerical points and benchmark the same workload across three execution modes.")
        controls = ttk.Frame(heading)
        controls.grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.config_start = self._button(controls, "Start", self._start, primary=True)
        self.config_stop = self._button(controls, "Stop", self._stop)
        self.config_start.pack(side="left", padx=(0, 7))
        self.config_stop.pack(side="left")
        self._config_run_controls()

        self._data_panel()
        settings = self._card(self.sheet)
        settings.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        for index in range(2):
            settings.columnconfigure(index, weight=1, uniform="settings")
        self._label(settings, "Execution settings", "Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 11))
        mode = self._choice(settings, "Execution mode", tuple(MODE_NAMES.values()), MODE_NAMES[self.vars["mode"].get()], 1, 0)
        scheduling = self._choice(settings, "Task scheduling", tuple(SCHEDULE_NAMES.values()),
                                  SCHEDULE_NAMES[self.vars["scheduling"].get()], 1, 1,
                                  "Static assigns work up front. Dynamic dispatches work to free workers. Guided shrinks batches.")
        schedule_values = tuple(SCHEDULE_NAMES)
        scheduling.bind("<<ComboboxSelected>>", lambda _: self.vars["scheduling"].set(schedule_values[scheduling.current()]))
        workers = self._field(settings, "workers", 2, 0)
        sequential_workers = tk.StringVar(settings, value="1")
        self._field(settings, "chunk_size", 2, 1)
        self._field(settings, "repetitions", 3, 0)
        self._field(settings, "seed", 3, 1)
        address = self._field(settings, "scheduler_address", 4, 0)

        def update_mode(_=None):
            selected_mode = tuple(MODE_NAMES)[mode.current()]
            self.vars["mode"].set(selected_mode)
            sequential = selected_mode == "sequential"
            workers.configure(textvariable=sequential_workers if sequential else self.vars["workers"])
            workers.state(["disabled"] if sequential else ["!disabled"])
            scheduling.state(["disabled"] if sequential else ["!disabled"])
            if selected_mode == "distributed":
                address.master.grid()
            else:
                address.master.grid_remove()

        mode.bind("<<ComboboxSelected>>", update_mode)
        update_mode()

        details = self._card(self.sheet)
        details.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        for index in range(2):
            details.columnconfigure(index, weight=1, uniform="details")
        self._label(details, "Clustering parameters", "Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        for index, key in enumerate(("clusters", "max_iter", "tolerance")):
            self._field(details, key, 1 + index // 2, index % 2)

    def _config_run_controls(self):
        if self.current_page == "config":
            self.config_start.state(["disabled"] if self.active is not None or self.closing else ["!disabled"])
            stopping = self.active is None or self.run_status == "Stopping"
            self.config_stop.state(["disabled"] if stopping else ["!disabled"])

    def _data_panel(self):
        card = self._card(self.sheet)
        card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        for index in range(2):
            card.columnconfigure(index, weight=1, uniform="data")
        self._label(card, "Dataset", "Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        self._choice(card, "Data source", ("Synthetic dataset", "Upload CSV or JSON"), self.data_source.get(), 1, 0,
                     variable=self.data_source).bind("<<ComboboxSelected>>", self._on_source)
        self.size_entry = self._field(card, "size", 1, 1)
        self.synthetic_info = self._surface(card)
        self.synthetic_info.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self._label(self.synthetic_info, "Synthetic data is generated from the size and seed when you start.").pack(anchor="w")
        actions = self._surface(self.synthetic_info)
        actions.pack(anchor="w", pady=(7, 0))
        for size in (10_000, 100_000, 1_000_000):
            self._button(actions, f"{size:,}", lambda value=size: self.vars["size"].set(str(value))).pack(side="left", padx=(0, 6))
        self.file_info = self._surface(card)
        self.file_info.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.file_info.columnconfigure(0, weight=1)
        path_label = ttk.Entry(self.file_info, textvariable=self.vars["data_path"])
        path_label.grid(row=0, column=0, sticky="ew")
        self._button(self.file_info, "Browse…", self._browse).grid(row=0, column=1, sticky="e", padx=(8, 0))
        help_text = self._label(self.file_info, "Use numeric CSV rows or a JSON array of points.", wraplength=425)
        help_text.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        delivery = Path(__file__).resolve().parents[1] / "datasets" / "delivery-points.csv"
        if delivery.is_file():
            self._button(self.file_info, "Use delivery locations", lambda: self.vars["data_path"].set(str(delivery))).grid(
                row=2, column=0, sticky="w", pady=(6, 0))
        self._on_source()

    def _on_source(self, _=None):
        upload = self.data_source.get() == "Upload CSV or JSON"
        self.size_entry.state(["disabled"] if upload else ["!disabled"])
        if upload:
            self.synthetic_info.grid_remove()
            self.file_info.grid()
        else:
            self.file_info.grid_remove()
            self.synthetic_info.grid()

    def _browse(self):
        path = filedialog.askopenfilename(parent=self.root, title="Choose a dataset", filetypes=(
            ("Datasets", "*.csv *.json"), ("CSV files", "*.csv"), ("JSON files", "*.json"), ("All files", "*.*"),
        ))
        if path:
            self.vars["data_path"].set(path)

    def _field(self, parent, key, row, col, hint=None):
        title, _, help_text = FIELDS[key]
        holder = self._field_holder(parent, title, row, col)
        entry = ttk.Entry(holder, textvariable=self.vars[key], width=14)
        entry.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        self._field_help(holder, hint or help_text)
        return entry

    def _choice(self, parent, title, choices, value, row, col, help_text=None, variable=None):
        holder = self._field_holder(parent, title, row, col)
        entry = ttk.Combobox(holder, values=choices, state="readonly", width=14, textvariable=variable)
        entry.set(value)
        entry.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        if help_text:
            self._field_help(holder, help_text)
        return entry

    def _field_holder(self, parent, title, row, col):
        holder = self._surface(parent)
        holder.columnconfigure(0, weight=1)
        holder.grid(row=row, column=col, sticky="new", padx=(0, 8) if col == 0 else (8, 0), pady=(0, 11))
        self._label(holder, title, "CardLabel.TLabel").grid(row=0, column=0, sticky="w")
        return holder

    def _field_help(self, holder, text):
        hint = self._label(holder, text, wraplength=220)
        hint.grid(row=2, column=0, sticky="ew", pady=(3, 0))

    def _configuration(self):
        config = {**DEFAULTS, "algorithm": "kmeans"}
        for key in ("mode", "scheduling"):
            config[key] = self.vars[key].get()
        keys = ["size", "workers", "chunk_size", "repetitions", "seed", "clusters", "max_iter", "tolerance"]
        upload = self.data_source.get() == "Upload CSV or JSON"
        if upload:
            path = self.vars["data_path"].get().strip()
            if not path or not Path(path).is_file():
                raise ValueError("Choose an existing CSV or JSON dataset.")
            config["data_path"] = path
            keys.remove("size")
        else:
            config["data_path"] = ""
        if config["mode"] == "sequential":
            config["workers"] = 1
            keys.remove("workers")
        config["scheduler_address"] = self.vars["scheduler_address"].get().strip() if config["mode"] == "distributed" else ""
        for key in keys:
            title, converter, _ = FIELDS[key]
            try:
                config[key] = converter(self.vars[key].get().strip())
            except ValueError as error:
                raise ValueError(f"{title} requires {'a whole number' if converter is int else 'a number'}.") from error
        return config

    def _start(self):
        if self.closing:
            return
        if self.active is not None:
            self.show("monitor")
            return
        try:
            config = self._configuration()
        except (ValueError, OSError) as error:
            messagebox.showerror("Check experiment settings", str(error), parent=self.root)
            return
        self.active = threading.Event()
        self.active_config = config
        self.metrics = {}
        self.log = []
        self.latest_result = None
        self.run_status = "Starting"
        self.results_source.set(RUN_SOURCES[0])
        self.rail_status.set("Experiment in progress")
        self._append_event(f"Starting {PROBLEM} · {MODE_NAMES[config['mode']]}.")
        self.show("monitor")
        self._monitor_update()
        threading.Thread(target=self._run_experiment, args=(config, self.active), daemon=True).start()

    def _run_experiment(self, config, stop_requested):
        try:
            experiment = Experiment(config, self.events.put)
            self.events.put({"type": "ready", "experiment": experiment})
            if stop_requested.is_set():
                experiment.stop()
            result = experiment.run()
            self.events.put({"type": "finished", "records": result})
        except Exception as error:
            self.events.put({"type": "finished", "error": str(error)})

    def _stop(self):
        if self.active is not None and self.run_status != "Stopping":
            self.active.set()
            if self.experiment is not None:
                self.experiment.stop()
            self.run_status = "Stopping"
            self.rail_status.set("Stopping experiment…")
            self._append_event("Stop requested.")
            self._config_run_controls()
            self._monitor_update()

    def _fail_worker(self):
        if self.experiment is None:
            return
        try:
            scheduled = self.experiment.simulate_failure()
        except ValueError:
            scheduled = False
        if scheduled is False:
            self._append_event("No local Dask worker is available for failure simulation yet.")
        else:
            self._append_event("Worker failure simulation requested.")
        self._monitor_update()

    def _drain_events(self):
        dirty = False
        for _ in range(400):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            kind = event.get("type")
            if kind == "ready":
                self.experiment = event["experiment"]
                if self.active.is_set():
                    self.experiment.stop()
            elif kind == "metrics":
                self.metrics.update({key: value for key, value in event.items() if key != "type"})
                if self.run_status == "Starting":
                    self.run_status = "Running"
                dirty = True
            elif kind == "event":
                self._append_event(str(event["message"]))
                dirty = True
            elif kind == "result":
                self.latest_result = event["record"]
                self.records.insert(0, self.latest_result)
                self._append_event(f"Run saved with status {self.latest_result.get('status', 'unknown')}.")
                dirty = True
            elif kind == "finished":
                self._finished(event)
                if self.closing and not self.exporting:
                    return
                dirty = True
            elif kind == "exported":
                self._exported(event)
                if self.closing and self.active is None:
                    self.root.destroy()
                    return
            elif kind == "study_loaded":
                self.study = event.get("records", [])
                self.study_error = event.get("error")
                self.loading_study = False
                if self.current_page == "results" and self.results_source.get() == RUN_SOURCES[1]:
                    self._refresh_results()
        if dirty:
            self._monitor_update()
        self.root.after(100, self._drain_events)

    def _append_event(self, message):
        self.log.append(f"[{time.strftime('%H:%M:%S')}]  {message}")
        self.log = self.log[-300:]

    def _finished(self, event):
        records = event.get("records") or []
        if records:
            self.latest_result = records[-1]
            self.metrics.update(self.latest_result.get("metrics", {}))
            self.metrics["elapsed_s"] = self.latest_result.get("elapsed_s")
        stopped_early = self.active.is_set() and len(records) < self.active_config.get("repetitions", 1)
        self.active = None
        self.experiment = None
        if event.get("error"):
            self.run_status = "Failed"
            self._append_event(event["error"])
            self.metrics["stage"] = event["error"]
        elif stopped_early and (not records or records[-1].get("status") == "completed"):
            self.run_status = "Cancelled"
            self.metrics["stage"] = "Remaining repetitions cancelled."
        else:
            self.run_status = str((self.latest_result or {}).get("status", "Cancelled")).capitalize()
        self.rail_status.set(f"Last run: {self.run_status.lower()}")
        if self.closing and not self.exporting:
            self.root.destroy()
        elif self.current_page == "results" and self.results_source.get() == RUN_SOURCES[0]:
            self._refresh_results()
        else:
            self._config_run_controls()

    def _monitor_page(self):
        self._heading("Live Monitor", "Follow run progress, worker activity and recovery events.")
        progress_card = self._card(self.sheet)
        progress_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        progress_card.columnconfigure(0, weight=1)
        self.monitor_title = self._label(progress_card, "", "Section.TLabel")
        self.monitor_title.grid(row=0, column=0, sticky="w")
        self.monitor_status = self._label(progress_card, "", "CardLabel.TLabel")
        self.monitor_status.grid(row=0, column=1, sticky="e", padx=(9, 0))
        self.progress = ttk.Progressbar(progress_card, maximum=100)
        self.progress.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(11, 7))
        self.monitor_stage = self._label(progress_card, "", wraplength=490)
        self.monitor_stage.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.stage_tasks = self._label(progress_card, "")
        self.stage_tasks.grid(row=3, column=0, columnspan=2, sticky="w", pady=(9, 4))
        self.stage_progress = ttk.Progressbar(progress_card, maximum=100)
        self.stage_progress.grid(row=4, column=0, columnspan=2, sticky="ew")
        control_bar = self._surface(progress_card)
        control_bar.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.stop_button = self._button(control_bar, "Stop experiment", self._stop)
        self.stop_button.pack(side="left", padx=(0, 7))
        self.failure_button = self._button(control_bar, "Simulate worker failure", self._fail_worker)
        self.failure_button.pack(side="left", padx=(0, 7))
        self.result_button = self._button(control_bar, "View result", lambda: self._inspect(self.latest_result), primary=True)
        self.result_button.pack(side="right")

        metrics, self.metric_values = self._metric_grid(self.sheet, (
            ("cpu", "Host CPU usage", "—"), ("ram", "Local process RAM", "—"), ("elapsed", "Elapsed time", "—"),
            ("workers", "Active workers", "—"), ("completed", "Completed tasks", "—"), ("failed", "Failed tasks", "—"),
            ("worker_failures", "Worker failures", "—"), ("recovered", "Recovered tasks", "—"), ("communication", "Communication", "—"),
        ), 3)
        metrics.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        workers = self._card(self.sheet)
        workers.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        workers.columnconfigure(0, weight=1)
        self.worker_activity_title = self._label(workers, "Worker activity", "Section.TLabel")
        self.worker_activity_title.grid(row=0, column=0, sticky="w")
        columns = (("worker", "Worker", 230), ("status", "Status", 120), ("done", "Completed", 90),
                   ("time", "Task time", 90))
        table, self.worker_table = self._table(workers, columns, 4, "none")
        table.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        activity = self._card(self.sheet)
        activity.grid(row=4, column=0, sticky="ew")
        self._label(activity, "Event log", "Section.TLabel").pack(anchor="w", pady=(0, 8))
        self.event_text = self._text_area(activity, height=8)
        self._monitor_update()

    def _monitor_update(self):
        if self.current_page != "monitor":
            return
        status = self.run_status
        mode = self.active_config.get("mode")
        algorithm = self.active_config.get("algorithm")
        title = f"{PROBLEM}  /  {MODE_NAMES[mode]}" if algorithm else "No experiment started"
        self.monitor_title.configure(text=title)
        self.monitor_status.configure(text=status)
        percent = self.metrics.get("progress") or 0
        if status == "Completed":
            percent = 100
        self.progress.configure(value=percent)
        stage = self.metrics.get("stage")
        if status == "Failed" and self.latest_result and self.latest_result.get("error"):
            stage = self.latest_result["error"]
        self.monitor_stage.configure(text=f"{percent:.0f}% overall  ·  {stage or status}" if algorithm else "Start a run from Configuration.")
        total_tasks = self.metrics.get("stage_total_tasks", 0)
        done_tasks = self.metrics.get("stage_completed_tasks", 0)
        if total_tasks:
            stage_percent = 100 * done_tasks / total_tasks
            self.stage_tasks.configure(text=f"Task stage  ·  {done_tasks:,} / {total_tasks:,}  ·  {stage_percent:.0f}%")
            self.stage_tasks.grid()
            self.stage_progress.configure(value=stage_percent)
            self.stage_progress.grid()
        else:
            self.stage_tasks.grid_remove()
            self.stage_progress.grid_remove()
        self.stop_button.state(["!disabled"] if self.active is not None and status != "Stopping" else ["disabled"])
        local_dask = mode == "distributed" and not self.active_config.get("scheduler_address")
        can_fail = self.active and local_dask and status == "Running" and self.metrics.get("active_workers", 0) > 0
        self.failure_button.state(["!disabled"] if can_fail else ["disabled"])
        self.result_button.state(["!disabled"] if self.latest_result is not None else ["disabled"])
        cpu = self.metrics.get("cpu_percent")
        system_ram = self.metrics.get("memory_mb")
        values = {
            "cpu": _format(cpu, "%", 1), "ram": _format(system_ram, " MiB", 0),
            "elapsed": _format(self.metrics.get("elapsed_s"), " s", 2),
            "workers": _format(self.metrics.get("active_workers"), decimals=0),
            "completed": _format(self.metrics.get("completed_tasks"), decimals=0),
            "failed": _format(self.metrics.get("failed_tasks"), decimals=0),
            "worker_failures": _format(self.metrics.get("worker_failures"), decimals=0),
            "recovered": _format(self.metrics.get("recovered_tasks"), decimals=0),
            "communication": _format(self.metrics.get("communication_s"), " s", 3),
        }
        avg_task = self.metrics.get("average_task_s")
        self.worker_activity_title.configure(
            text=f"Worker activity  ·  mean task {avg_task * 1000:.3g} ms" if avg_task else "Worker activity"
        )
        for key, label in self.metric_values.items():
            label.configure(text=values[key])
        observed = worker_rows(self.metrics)
        existing = set(self.worker_table.get_children())
        for index, (name, worker) in enumerate(observed):
            done = worker.get("completed_tasks", worker.get("tasks", 0))
            worker_status = str(worker.get("status") or ("Active" if self.active else "Finished")).capitalize()
            values = (name, worker_status, done, _format(worker_seconds(worker), " s", 3))
            if name in existing:
                self.worker_table.item(name, values=values)
                existing.remove(name)
            else:
                self.worker_table.insert("", "end", iid=name, values=values, tags=("stripe",) if index % 2 else ())
        if existing:
            self.worker_table.delete(*existing)
        text = "\n".join(self.log) if self.log else "Run and recovery messages appear here."
        self._set_text(self.event_text, text, at_end=True)

    @staticmethod
    def _text_area(parent, height):
        frame = ttk.Frame(parent, style="Surface.TFrame")
        frame.pack(fill="both", expand=True)
        box = tk.Text(frame, wrap="word", height=height, font=(FONT, 10), background="#F4F7F6",
                      foreground=INK, relief="flat", highlightthickness=1, highlightbackground=BORDER,
                      highlightcolor=TEAL, padx=9, pady=7, state="disabled")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        box.pack(side="left", fill="both", expand=True)
        return box

    @staticmethod
    def _set_text(box, text, at_end=False):
        if box.get("1.0", "end-1c") == text:
            return
        follow = at_end and box.yview()[1] >= 0.97
        offset = box.yview()[0]
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")
        if follow:
            box.see("end")
        else:
            box.yview_moveto(offset)

    def _results_records(self):
        if self.results_source.get() == RUN_SOURCES[0]:
            return self.records
        return self.study or []

    def _read_study(self):
        try:
            records = [record for record in load_study() if record.get("config", {}).get("algorithm") == "kmeans"]
            records.sort(key=lambda record: record["started"], reverse=True)
            self.events.put({"type": "study_loaded", "records": records})
        except (OSError, ValueError) as error:
            self.events.put({"type": "study_loaded", "error": str(error)})

    def _results_page(self):
        self._heading("Results", "Compare performance, inspect individual tasks and export saved experiments.")
        source = self.results_source.get()
        if source == RUN_SOURCES[1] and self.study is None and not self.loading_study:
            self.loading_study = True
            threading.Thread(target=self._read_study, daemon=True).start()

        records = self._results_records()
        chooser = self._card(self.sheet, (14, 9))
        chooser.grid(row=1, column=0, sticky="ew", pady=(0, 11))
        chooser.columnconfigure(1, weight=1)
        self._label(chooser, "Results source", "CardLabel.TLabel").grid(row=0, column=0, padx=(0, 7), sticky="w")
        source_box = ttk.Combobox(chooser, values=RUN_SOURCES, width=15, state="readonly", textvariable=self.results_source)
        source_box.grid(row=0, column=1, sticky="w")
        source_box.bind("<<ComboboxSelected>>", lambda _: self._refresh_results())
        self.csv_button = self._button(chooser, "Export CSV…", lambda: self._export("csv"))
        self.csv_button.grid(row=0, column=2, sticky="e", padx=(6, 0))
        self.pdf_button = self._button(chooser, "Generate PDF…", lambda: self._export("pdf"), primary=True)
        self.pdf_button.grid(row=0, column=3, sticky="e", padx=(6, 0))

        if not records:
            self.csv_button.state(["disabled"])
            self.pdf_button.state(["disabled"])
            empty = self._card(self.sheet)
            empty.grid(row=2, column=0, sticky="ew")
            message = self.history_error or "Run an experiment to populate your results."
            if source == RUN_SOURCES[1]:
                message = "Loading recorded study…" if self.loading_study else self.study_error or "No recorded study was found."
            self._label(empty, message, wraplength=495).pack(anchor="w")
            return

        card = self._card(self.sheet, (12, 10))
        card.grid(row=2, column=0, sticky="ew")
        self.results_notebook = ttk.Notebook(card)
        self.results_notebook.pack(fill="x")
        performance = ttk.Frame(self.results_notebook, style="Surface.TFrame", padding=(9, 8))
        timeline = ttk.Frame(self.results_notebook, style="Surface.TFrame", padding=(9, 8))
        history = ttk.Frame(self.results_notebook, style="Surface.TFrame", padding=(9, 8))
        for page, name in ((performance, "Performance charts"), (timeline, "Worker timeline"), (history, "Run history")):
            self.results_notebook.add(page, text=name)
        self._performance_tab(performance, records)
        self._timeline_tab(timeline, records)
        self._history_tab(history, records)
        self.results_notebook.select(self.results_tab)
        self.results_notebook.bind("<<NotebookTabChanged>>", self._results_tab_changed)
        self.results_notebook.enable_traversal()
        self._history_controls()

    def _refresh_results(self):
        self.current_page = None
        self.show("results")

    def _results_tab_changed(self, _=None):
        self.results_tab = self.results_notebook.index("current")
        self._history_controls()

    def _performance_tab(self, parent, records):
        scope = self.selection[self.results_source.get()]
        filtered = [record for record in records if not scope or str(record["id"]) in scope]
        self.workloads = defaultdict(list)
        for record in filtered:
            if record["status"] == "completed":
                self.workloads[workload_key(record["config"])].append(record)

        scope_toolbar = self._surface(parent)
        scope_toolbar.pack(fill="x", pady=(0, 5))
        if scope:
            message = f"Comparing {len(filtered)} selected runs. Charts use completed runs."
            self._button(scope_toolbar, "Use all runs", self._clear_scope).pack(side="right")
        else:
            message = f"{len(records)} saved runs. Use Run history to compare a specific selection."
        scope_text = self._label(scope_toolbar, message, wraplength=330)
        scope_text.pack(side="left", fill="x", expand=True)
        if not self.workloads:
            self._label(parent, "No completed runs in this selection.", "Section.TLabel").pack(anchor="w", pady=7)
            return

        form = self._surface(parent)
        form.pack(fill="x")
        for index in range(2):
            form.columnconfigure(index, weight=1, uniform="comparison")
        self.workload_keys = list(self.workloads)
        if self.performance_workload not in self.workloads:
            self.performance_workload = max(
                self.workloads,
                key=lambda key: (len({run["config"]["mode"] for run in self.workloads[key]}), len(self.workloads[key])),
            )
            self.performance_policy = self.performance_chunk = self.performance_workers = None
        self.workload_selector = self._choice(form, "Dataset and clustering settings", (), "", 0, 0)
        self._set_options(self.workload_selector, [self._workload_label(self.workloads[key][0]) for key in self.workload_keys],
                          self.workload_keys.index(self.performance_workload))
        self.schedule_selector = self._choice(form, "Parallel scheduling", (), "", 0, 1)
        self.chunk_selector = self._choice(form, "Fixed chunk size for first two charts", (), "", 1, 0)
        self.worker_selector = self._choice(form, "Parallel workers for time charts", (), "", 1, 1)
        for widget, callback in ((self.workload_selector, self._performance_workload_changed),
                                 (self.schedule_selector, self._performance_schedule_changed),
                                 (self.chunk_selector, self._performance_chunk_changed),
                                 (self.worker_selector, self._render_performance)):
            widget.bind("<<ComboboxSelected>>", callback)
        self.performance_fig, self.performance_canvas = self._figure(parent, 540)
        self.performance_toolbar = NavigationToolbar2Tk(self.performance_canvas, parent)
        self.performance_toolbar.configure(background=SURFACE)
        self._label(parent, "Speedup is mean sequential time divided by mean parallel time. Efficiency is speedup divided by workers.",
                    wraplength=560).pack(anchor="w", pady=(4, 0))
        self._performance_workload_changed()

    @staticmethod
    def _set_options(widget, labels, index=0):
        widget.configure(values=labels)
        if labels:
            widget.current(index)
        else:
            widget.set("")

    @staticmethod
    def _workload_label(record):
        config = record["config"]
        digest = config.get("data_sha256")
        source = _dataset_name(record)
        if digest:
            source = f"{source} [{digest[:6]}]"
        return f"{source} · K={config['clusters']} · seed {config['seed']} · {config['max_iter']} iter · {config['tolerance']:g} tol"

    def _performance_workload_changed(self, _=None):
        key = self.workload_keys[self.workload_selector.current()]
        if self.performance_workload != key:
            self.performance_policy = self.performance_chunk = self.performance_workers = None
        self.performance_workload = key
        configs = [record["config"] for record in self.workloads[key]]
        modes_by_policy = defaultdict(set)
        for config in configs:
            if config["mode"] != "sequential":
                modes_by_policy[config["scheduling"]].add(config["mode"])
        self.policy_keys = [key for key in SCHEDULE_NAMES if key in modes_by_policy] or ["dynamic"]
        if self.performance_policy not in self.policy_keys:
            self.performance_policy = max(self.policy_keys, key=lambda policy: len(modes_by_policy[policy]))
        self._set_options(self.schedule_selector, [SCHEDULE_NAMES[key] for key in self.policy_keys],
                          self.policy_keys.index(self.performance_policy))
        self._performance_schedule_changed()

    def _performance_schedule_changed(self, _=None):
        self.performance_policy = self.policy_keys[self.schedule_selector.current()]
        self.performance_rows = []
        for record in self.workloads[self.performance_workload]:
            config = record["config"]
            mode = config["mode"]
            if mode == "sequential" or config["scheduling"] == self.performance_policy:
                self.performance_rows.append({"mode": mode, "scheduler_address": config.get("scheduler_address"),
                                              "workers": 1 if mode == "sequential" else config["workers"],
                                              "chunk_size": config["chunk_size"], "elapsed_s": record["elapsed_s"]})
        chunk_coverage = defaultdict(set)
        for row in self.performance_rows:
            chunk_coverage[row["chunk_size"]].add(row["mode"])
        self.chunk_sizes = sorted(chunk_coverage)
        if self.performance_chunk not in chunk_coverage:
            self.performance_chunk = max(self.chunk_sizes, key=lambda size: (len(chunk_coverage[size]), size == DEFAULTS["chunk_size"]))
        self._set_options(self.chunk_selector, [f"{size:,}" for size in self.chunk_sizes],
                          self.chunk_sizes.index(self.performance_chunk))
        self._performance_chunk_changed()

    def _performance_chunk_changed(self, _=None):
        self.performance_chunk = self.chunk_sizes[self.chunk_selector.current()]
        worker_coverage = defaultdict(set)
        for row in self.performance_rows:
            if row["mode"] != "sequential":
                available = worker_coverage[row["workers"]]
                if row["chunk_size"] == self.performance_chunk:
                    available.add(row["mode"])
        self.worker_options = sorted(worker_coverage) or [1]
        if self.performance_workers not in self.worker_options:
            self.performance_workers = max(self.worker_options,
                                           key=lambda count: (len(worker_coverage[count]), count == DEFAULTS["workers"]))
        self._set_options(self.worker_selector, [str(count) for count in self.worker_options],
                          self.worker_options.index(self.performance_workers))
        self._render_performance()

    def _render_performance(self, _=None):
        self.performance_workers = self.worker_options[self.worker_selector.current()]
        draw_performance(self.performance_fig, self.performance_rows, self.performance_chunk, self.performance_workers)
        self.performance_canvas.draw_idle()

    def _clear_scope(self):
        self.selection[self.results_source.get()] = []
        self.results_tab = 0
        self._refresh_results()

    def _timeline_tab(self, parent, records):
        self.timeline_records = [record for record in records if record.get("metrics", {}).get("timeline")]
        if not self.timeline_records:
            self._label(parent, "No task timings are available in this source. Run an experiment to record its timeline.",
                        wraplength=430).pack(anchor="w", pady=10)
            return

        form = self._surface(parent)
        form.pack(fill="x")
        form.columnconfigure(0, weight=3)
        form.columnconfigure(1, weight=1)
        self.timeline_run_selector = self._choice(form, "Run", (), "", 0, 0)
        self.timeline_stage_selector = self._choice(form, "Task stage", (), "", 0, 1)
        keys = [str(record["id"]) for record in self.timeline_records]
        if self.timeline_run_id not in keys:
            self.timeline_run_id = keys[0]
        self._set_options(self.timeline_run_selector, [self._timeline_run_label(record) for record in self.timeline_records],
                          keys.index(self.timeline_run_id))
        self.timeline_run_selector.bind("<<ComboboxSelected>>", self._timeline_run_changed)
        self.timeline_stage_selector.bind("<<ComboboxSelected>>", self._timeline_stage_changed)
        self.timeline_note = self._label(parent, "", wraplength=560)
        self.timeline_note.pack(anchor="w", pady=(0, 3))
        self.timeline_balance = self._label(parent, "", "CardLabel.TLabel", wraplength=560)
        self.timeline_balance.pack(anchor="w", pady=(0, 3))
        self.timeline_selection = self._label(parent, "", wraplength=560)
        self.timeline_selection.pack(anchor="w", pady=(0, 3))
        self.timeline_fig, self.timeline_canvas = self._figure(parent, 345)
        self.timeline_toolbar = NavigationToolbar2Tk(self.timeline_canvas, parent)
        self.timeline_toolbar.configure(background=SURFACE)
        self.timeline_canvas.mpl_connect("button_press_event", self._pick_timeline_task)
        self._timeline_run_changed()

    @staticmethod
    def _timeline_run_label(record):
        config = record["config"]
        w_count = 1 if config["mode"] == "sequential" else config["workers"]
        return (f"{MODE_NAMES[config['mode']]} · {_dataset_name(record)} · {w_count} worker(s)"
                f" · {config['chunk_size']:,}/chunk · {config['scheduling']} · {str(record['id'])[-6:]}")

    def _timeline_run_changed(self, _=None):
        record = self.timeline_records[self.timeline_run_selector.current()]
        self.timeline_run_id = str(record["id"])
        metrics = record["metrics"]
        self.timeline_tasks = defaultdict(list)
        recovered_stage = None
        for task in metrics["timeline"]:
            self.timeline_tasks[task["stage"]].append(task)
            if recovered_stage is None and task.get("retries"):
                recovered_stage = task["stage"]
        self.timeline_stages = sorted(self.timeline_tasks)
        first = self.timeline_stages.index(recovered_stage) if recovered_stage is not None else 0
        labels = [f"{stage} · {len(self.timeline_tasks[stage]):,} tasks" for stage in self.timeline_stages]
        self._set_options(self.timeline_stage_selector, labels, first)
        note = "Each bar is a completed task. Orange bars show tasks that succeeded after retry."
        if metrics.get("timeline_clock_aligned") is False:
            note += " Worker clocks on different hosts can disagree."
        self.timeline_note.configure(text=note)
        self._timeline_stage_changed()

    def _timeline_stage_changed(self, _=None):
        stage = self.timeline_stages[self.timeline_stage_selector.current()]
        tasks = self.timeline_tasks[stage]
        self.timeline_axis, self.timeline_indexes = draw_timeline(self.timeline_fig, tasks)
        self.timeline_balance.configure(text=timeline_balance_summary(tasks))
        self.timeline_selection.configure(text="Select a bar to see its task number, worker and timing.")
        self.timeline_toolbar.update()
        self.timeline_canvas.draw_idle()

    def _pick_timeline_task(self, event):
        if self.timeline_toolbar.mode or event.inaxes is not self.timeline_axis or event.button != 1:
            return
        task = timeline_task(self.timeline_indexes, event.xdata, event.ydata)
        if task:
            elapsed = task["end_s"] - task["start_s"]
            self.timeline_selection.configure(text=(
                f"Stage {task['stage']} · task {task['task']} · {task['worker']} · PID {task['pid']} · "
                f"{task['start_s']:.6f} to {task['end_s']:.6f} s · {elapsed * 1000:.3g} ms"
                + (f" · {task['retries']} retries" if task.get("retries") else "")
            ))

    def _history_tab(self, parent, records):
        self._label(parent, "Saved experiments", "Section.TLabel").pack(anchor="w", pady=(2, 8))
        table, self.history_tree = self._table(parent, RUN_COLUMNS, min(10, max(3, len(records))), "extended")
        table.pack(fill="x")
        self._fill_runs(self.history_tree, records)
        for key in self.selection[self.results_source.get()]:
            if self.history_tree.exists(key):
                self.history_tree.selection_add(key)
        self.history_hint = self._label(parent, "", wraplength=470)
        self.history_hint.pack(fill="x", pady=(6, 8))
        self.history_tree.bind("<<TreeviewSelect>>", lambda _: self._history_controls())
        self.history_tree.bind("<Double-1>", lambda _: self._inspect_selection(self.history_tree))
        self.history_tree.bind("<Return>", lambda _: self._inspect_selection(self.history_tree))
        actions = self._surface(parent)
        actions.pack(fill="x")
        self.compare_button = self._button(actions, "Compare selected", self._compare_selected, primary=True)
        self.inspect_button = self._button(actions, "View details", lambda: self._inspect_selection(self.history_tree))
        self.timeline_button = self._button(actions, "View timeline", self._show_selected_timeline)
        for button in (self.compare_button, self.inspect_button, self.timeline_button):
            button.pack(side="left", padx=(0, 6))

    def _history_controls(self):
        if self.current_page != "results" or not self._results_records():
            return
        chosen = self.history_tree.selection()
        one = len(chosen) == 1
        self.compare_button.state(["!disabled"] if chosen else ["disabled"])
        self.inspect_button.state(["!disabled"] if one else ["disabled"])
        show_timeline = one and any(str(record["id"]) == chosen[0] for record in self.timeline_records)
        self.timeline_button.state(["!disabled"] if show_timeline else ["disabled"])
        self.history_hint.configure(text=f"{len(chosen)} selected. Use Ctrl or Shift to select multiple runs. Exports include all runs if none are selected.")
        self.csv_button.configure(text=f"Export CSV ({len(chosen)})…" if chosen else "Export CSV…")
        self.pdf_button.configure(text=f"Generate PDF ({len(chosen)})…" if chosen else "Generate PDF…")
        for button in (self.csv_button, self.pdf_button):
            button.state(["disabled"] if self.exporting else ["!disabled"])

    def _compare_selected(self):
        self.selection[self.results_source.get()] = list(self.history_tree.selection())
        self.results_tab = 0
        self._refresh_results()

    def _show_selected_timeline(self):
        self.timeline_run_id = self.history_tree.selection()[0]
        index = next(index for index, run in enumerate(self.timeline_records) if str(run["id"]) == self.timeline_run_id)
        self.timeline_run_selector.current(index)
        self._timeline_run_changed()
        self.results_notebook.select(1)
        self.canvas.yview_moveto(0)

    def _inspect_selection(self, tree):
        chosen = tree.selection()
        if chosen:
            record = next((row for row in self._results_records() if str(row["id"]) == chosen[0]), None)
            self._inspect(record)

    def _inspect(self, record):
        if not record:
            return
        details = tk.Toplevel(self.root, background=BACKGROUND)
        details.title("Experiment details")
        details.transient(self.root)
        width = min(740, self.root.winfo_width())
        height = min(580, self.root.winfo_height())
        details.geometry(f"{width}x{height}+{self.root.winfo_rootx() + 18}+{self.root.winfo_rooty() + 14}")
        details.minsize(430, 320)
        details.bind("<Escape>", lambda _: details.destroy())
        frame = ttk.Frame(details, padding=18)
        frame.pack(fill="both", expand=True)
        config = record.get("config") or {}
        mode = MODE_NAMES.get(config.get("mode"), "Unknown mode")
        ttk.Label(frame, text=PROBLEM, style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text=f"{mode}  ·  {_stamp(record)}  ·  {str(record.get('status', '')).capitalize()}",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(0, 12))
        self._button(frame, "Close", details.destroy).pack(side="bottom", anchor="e", pady=(8, 0))
        notebook = ttk.Notebook(frame)
        notebook.pack(fill="both", expand=True)
        metric = record.get("metrics") or {}
        result_entries = record.get("result") or {}
        if not isinstance(result_entries, dict):
            result_entries = {"result": result_entries}
        result = [f"Result: {_format(record.get('elapsed_s'), ' s', 3)} elapsed"]
        for key, value in result_entries.items():
            result.append(f"{key.replace('_', ' ').capitalize()}: {_result_value(value)}")
        if record.get("error"):
            result.append(f"\nError: {record['error']}")
        information = {
            "Result": "\n".join(result),
            "Settings": "\n".join(f"{FIELDS.get(key, (key.replace('_', ' ').capitalize(),))[0]}: {value}"
                                    for key, value in config.items() if value is not None and value != ""),
            "Metrics": "\n".join([
                f"Peak memory: {_format(record.get('peak_memory_mb'), ' MiB', 2)}",
                f"Communication: {_format(metric.get('communication_s'), ' s', 3)}",
                *(f"{key.replace('_', ' ').capitalize()}: {_result_value(value)}"
                  for key, value in metric.items() if key not in {"workers", "communication_s", "timeline"}),
            ]),
        }
        for name, contents in information.items():
            tab = ttk.Frame(notebook, padding=8, style="Surface.TFrame")
            notebook.add(tab, text=name)
            self._set_text(self._text_area(tab, height=12), contents)
        notebook.enable_traversal()
        details.focus_set()

    @staticmethod
    def _figure(parent, height):
        figure = create_figure()
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.get_tk_widget().configure(height=height, background=SURFACE, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True, pady=(5, 0))
        return figure, canvas

    def _export(self, kind):
        if self.exporting or self.closing or not self._results_records():
            return
        selected = set(self.history_tree.selection())
        records = [record for record in self._results_records() if not selected or str(record["id"]) in selected]
        if not records:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Save experiment results", defaultextension=f".{kind}",
                                            initialfile=f"parallel-lab-results.{kind}", filetypes=((kind.upper(), f"*.{kind}"),))
        if path:
            self.exporting = True
            self._history_controls()
            threading.Thread(target=self._write_export, args=(kind, records, path)).start()

    def _write_export(self, kind, records, path):
        destination = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as stream:
                temporary = Path(stream.name)
            if kind == "csv":
                export_csv(records, temporary)
            else:
                export_pdf(records, temporary)
            temporary.replace(destination)
        except Exception as error:
            self.events.put({"type": "exported", "error": str(error)})
        else:
            self.events.put({"type": "exported", "path": path})
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _exported(self, event):
        self.exporting = False
        self._history_controls()
        if event.get("error"):
            messagebox.showerror("Export failed", event["error"], parent=self.root)
        elif not self.closing:
            messagebox.showinfo("Results exported", f"Saved to\n{event['path']}", parent=self.root)

    def close(self):
        if self.active is None:
            if self.exporting:
                self.closing = True
                self.rail_status.set("Finishing export…")
            else:
                self.root.destroy()
        elif not self.closing and messagebox.askyesno("Experiment in progress", "Stop the current experiment and close?", parent=self.root):
            self.closing = True
            self._stop()


def main():
    root = tk.Tk()
    LabApp(root)
    root.mainloop()
