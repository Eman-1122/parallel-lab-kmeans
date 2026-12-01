"""Experiment lifecycle, local measurements, and persistent history."""

import csv
import hashlib
import json
import math
import os
import sqlite3
import statistics
import threading
import time
import uuid
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from .algorithms import solve
from .runtime import RunCancelled, Runtime


DEFAULTS = dict(
    algorithm="kmeans", mode="sequential", scheduling="dynamic",
    size=10_000, workers=2, chunk_size=1_000, seed=42, repetitions=3,
    clusters=4, max_iter=100, tolerance=0.0001,
    data_path="", scheduler_address="",
)

ALGORITHMS = ("kmeans",)
MODES = ("sequential", "multiprocessing", "distributed")
POLICIES = ("static", "dynamic", "guided")


def _db():
    root = Path(os.environ.get("COMPUTE_LAB_HOME") or
                Path.home() / ".parallel-lab")
    root.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(root / "experiments.sqlite3", timeout=15)
    con.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, started TEXT, record TEXT)")
    return con


def save_record(record):
    con = _db()
    try:
        with con:
            con.execute("INSERT INTO runs VALUES (?, ?, ?)", (
                record["id"], record["started"], json.dumps(record, allow_nan=False)))
    finally:
        con.close()


def load_history():
    con = _db()
    try:
        return [json.loads(row[0]) for row in con.execute(
            "SELECT record FROM runs ORDER BY started DESC")]
    finally:
        con.close()


def load_study():
    path = Path(__file__).resolve().parent.parent / "experiments" / "kmeans-results.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _config(values):
    cfg = {**DEFAULTS, **values}
    algo = cfg["algorithm"]
    if algo not in ALGORITHMS or cfg["mode"] not in MODES or cfg["scheduling"] not in POLICIES:
        raise ValueError("Select a valid algorithm, mode and scheduling policy.")
    integers = ("size", "workers", "chunk_size", "seed", "repetitions", "clusters", "max_iter")
    for key in integers:
        value = int(str(cfg[key]).strip())
        if value < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid value for {key.replace('_', ' ')}.")
        cfg[key] = value
    if cfg["mode"] == "sequential":
        cfg["workers"] = 1
    cfg["tolerance"] = float(cfg["tolerance"])
    if not math.isfinite(cfg["tolerance"]) or cfg["tolerance"] < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    return cfg


class Experiment:
    def __init__(self, config, emit):
        self.config = _config(config)
        self.emit = emit
        self.cancel = threading.Event()
        self.runtime = None

    def stop(self):
        self.cancel.set()

    def simulate_failure(self):
        if self.runtime is None:
            raise ValueError("Start a local distributed experiment first.")
        return self.runtime.simulate_failure()

    def run(self):
        records = []
        for index in range(self.config["repetitions"]):
            if self.cancel.is_set():
                break
            record = self._once(index + 1)
            save_record(record)
            records.append(record)
            self.emit({"type": "result", "record": record})
            if record["status"] != "completed":
                break
        return records

    def _once(self, repetition):
        cfg = self.config.copy()
        started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        clock = time.perf_counter()
        events = []
        def publish(event):
            if event.get("type") == "event":
                events.append({**{k: v for k, v in event.items() if k != "type"},
                               "elapsed_s": time.perf_counter() - clock})
            self.emit(event)

        def progress(percent, stage):
            self.emit(dict(type="metrics", progress=percent, stage=stage))

        done = threading.Event()
        parent = psutil.Process()
        peak = 0.0
        cpu_samples = []
        def monitor():
            nonlocal peak
            psutil.cpu_percent()
            while True:
                total = 0
                for process in [parent, *parent.children(recursive=True)]:
                    try:
                        total += process.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                usage = psutil.cpu_percent()
                elapsed = time.perf_counter() - clock
                if elapsed >= 0.10:
                    cpu_samples.append(usage)
                memory = total / 2**20
                peak = max(peak, memory)
                self.emit(dict(type="metrics", cpu_percent=usage if elapsed >= 0.10 else None, memory_mb=memory,
                               elapsed_s=elapsed))
                if done.wait(0.10):
                    break

        progress(0, f"Starting repetition {repetition} of {cfg['repetitions']}")
        sampler = threading.Thread(target=monitor, daemon=True)
        sampler.start()
        result, metrics, error = {}, {}, ""
        status = "completed"
        rt = None
        try:
            with ExitStack() as resources:
                run_cfg = cfg.copy()
                if cfg["data_path"]:
                    directory = resources.enter_context(TemporaryDirectory(prefix="parallel-lab-"))
                    original = Path(cfg["data_path"])
                    snapshot = Path(directory) / ("dataset" + original.suffix)
                    digest = hashlib.sha256()
                    with original.open("rb") as source, snapshot.open("wb") as out:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            if self.cancel.is_set():
                                raise RunCancelled("Stopped while reading the input dataset.")
                            out.write(block)
                            digest.update(block)
                    cfg["data_sha256"] = digest.hexdigest()
                    run_cfg["data_path"] = str(snapshot)
                rt = Runtime(cfg["mode"], cfg["workers"], cfg["scheduling"],
                             publish, self.cancel, cfg["scheduler_address"])
                with rt:
                    self.runtime = rt
                    result = solve(run_cfg, rt, progress)
                    rt.check_cancel()
        except RunCancelled as exc:
            status, error = "cancelled", str(exc) or "Stopped by user."
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            self.runtime = None
            elapsed = time.perf_counter() - clock
            done.set()
            sampler.join()
            if rt is not None:
                metrics = rt.metrics()
        metrics.update(events=events, mean_host_cpu_percent=(
            statistics.fmean(cpu_samples) if cpu_samples else None))
        if status == "completed":
            progress(100, "Completed")
        return dict(id=uuid.uuid4().hex, started=started, repetition=repetition,
                    config=cfg.copy(), status=status, elapsed_s=elapsed,
                    peak_memory_mb=peak, result=result, metrics=metrics, error=error)


def workload_key(cfg):
    keys = ["algorithm", "seed", "data_sha256", "clusters", "max_iter", "tolerance"]
    if not cfg.get("data_sha256"):
        keys.append("size")
    return tuple(cfg.get(key) for key in keys)


def comparison_rows(records):
    baselines = defaultdict(list)
    for r in records:
        cfg = r["config"]
        if r["status"] == "completed" and cfg["mode"] == "sequential":
            baselines[workload_key(cfg)].append(r["elapsed_s"])
    rows = []
    for r in records:
        cfg = r["config"]
        count = 1 if cfg["mode"] == "sequential" else cfg["workers"]
        baseline = baselines.get(workload_key(cfg))
        speed = None
        if baseline and r["status"] == "completed" and r["elapsed_s"] > 0:
            speed = statistics.fmean(baseline) / r["elapsed_s"]
        algo = cfg["algorithm"]
        input_size = r.get("result", {}).get("points")
        if input_size is None and not cfg["data_path"]:
            input_size = cfg["size"]
        rows.append(dict(id=r["id"], algorithm=algo, size=input_size,
                         scheduler_address=cfg.get("scheduler_address", ""),
                         mode=cfg["mode"], scheduling=cfg["scheduling"], workers=count,
                         elapsed_s=r["elapsed_s"], speedup=speed,
                         efficiency=None if speed is None else speed / count,
                         peak_memory_mb=r["peak_memory_mb"]))
    return rows


def export_csv(records, path):
    rows = comparison_rows(records)
    if not rows:
        raise ValueError("Select experiments to export.")
    with open(path, "w", encoding="utf-8-sig", newline="") as out:
        columns = ["started", "status", "error", "iterations", "inertia", "completed_tasks",
                   "failed_tasks", "recovered_tasks", "scatter_s", "dispatch_s",
                   "result_collection_s", "communication_s", "task_time_s",
                   "config", "result", "metrics"]
        writer = csv.DictWriter(out, fieldnames=[*rows[0], *columns])
        writer.writeheader()
        for row, record in zip(rows, records):
            metrics = {k: v for k, v in record["metrics"].items() if k != "timeline"}
            result = record["result"]
            writer.writerow({
                **row, **{k: record[k] for k in ("started", "status", "error")},
                **{k: result.get(k) for k in ("iterations", "inertia")},
                **{k: metrics.get(k) for k in ("completed_tasks", "failed_tasks", "recovered_tasks",
                                               "scatter_s", "dispatch_s", "result_collection_s",
                                               "communication_s", "task_time_s")},
                "config": json.dumps(record["config"]), "result": json.dumps(result),
                "metrics": json.dumps(metrics),
            })


def export_pdf(records, path):
    from .reports import write_report
    write_report(records, path)
