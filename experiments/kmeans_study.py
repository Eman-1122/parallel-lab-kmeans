"""Reproduce the K-Means performance study with subprocess isolation per trial."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from lab.experiment import Experiment, MODES, POLICIES


def cases():
    base = dict(algorithm="kmeans", scheduling="guided", workers=2, clusters=4,
                size=100_000, chunk_size=10_000, seed=42, repetitions=1)
    for mode in MODES:
        workers = 1 if mode == "sequential" else 2
        config = {**base, "mode": mode, "workers": workers}
        for size in (10_000, 100_000, 1_000_000):
            yield "scale", {**config, "size": size}
        for k in (3, 7):
            yield "clusters", {**config, "clusters": k}
        yield "delivery", {**config, "clusters": 7, "data_path": "datasets/delivery-points.csv"}
    for mode in ("multiprocessing", "distributed"):
        for workers in (1, 4, 8):
            yield "workers", {**base, "mode": mode, "workers": workers, "size": 1_000_000}
    for mode in ("multiprocessing", "distributed"):
        for chunk in (100, 1000, 10_000, 50_000):
            yield "chunks", {**base, "mode": mode, "chunk_size": chunk}
    for mode in ("multiprocessing", "distributed"):
        for policy in POLICIES:
            yield "schedule", {**base, "mode": mode, "size": 1_000_000,
                               "workers": 4, "chunk_size": 25_000, "scheduling": policy}


def _run_isolated(config):
    """Run a single trial in a fresh Python process to prevent cross-run RSS contamination."""
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.kmeans_study", "--single", json.dumps(config)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "Isolated trial failed.")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RECORD:"):
            return json.loads(line[len("RECORD:"):])
    raise RuntimeError("Isolated trial did not emit a record.")


def _execute_single(config):
    record, = Experiment(config, lambda _: None).run()
    if record["status"] != "completed":
        raise RuntimeError(record["error"])
    if len(record["metrics"].get("timeline", [])) != record["metrics"]["completed_tasks"]:
        raise RuntimeError("A published result must contain a complete task timeline.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/kmeans-results.jsonl"))
    parser.add_argument("--group", action="append")
    parser.add_argument("--single", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single:
        record = _execute_single(json.loads(args.single))
        print("RECORD:" + json.dumps(record, separators=(",", ":"), allow_nan=False), flush=True)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = []
    if args.output.is_file():
        previous = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines() if line.strip()]
    for group, config in cases():
        if args.group and group not in args.group:
            continue
        done = {
            r["repeat"] for r in previous
            if r["group"] == group and all(r["config"].get(key) == val for key, val in config.items())
        }
        for repeat in range(1, 4):
            if repeat in done:
                continue
            record = _run_isolated(config)
            record.update(group=group, repeat=repeat)
            with args.output.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            print(
                f"{group:9s} {config['mode']:15s} N={config['size']:7d} K={config['clusters']} "
                f"w={config['workers']} ch={config['chunk_size']:5d} {config['scheduling']:7s} "
                f"rep={repeat} wall={record['elapsed_s']:.3f}s mem={record['peak_memory_mb']:.1f}MiB",
                flush=True,
            )


if __name__ == "__main__":
    main()
