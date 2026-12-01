"""Demonstrate Dask worker recovery with a deterministic K-Means workload."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from lab.experiment import Experiment


CONFIG = dict(algorithm="kmeans", mode="distributed", scheduling="static",
              size=1_000_000, clusters=20, workers=2, chunk_size=10_000,
              seed=42, max_iter=15, repetitions=1)


def demonstrate():
    reference, = Experiment(CONFIG, lambda event: None).run()
    if reference["status"] != "completed":
        raise RuntimeError(f"Reference experiment failed: {reference['error']}")

    events = []
    started = perf_counter()
    requested = False

    def publish(event):
        nonlocal requested
        elapsed = perf_counter() - started
        if event["type"] == "event":
            events.append({"elapsed_s": elapsed, **event})
        if (not requested and event["type"] == "metrics"
                and event.get("stage_total_tasks") == (CONFIG["size"] + CONFIG["chunk_size"] - 1) // CONFIG["chunk_size"]
                and event["stage_completed_tasks"] < event["stage_total_tasks"]
                and event["active_workers"] == CONFIG["workers"]):
            requested = trial.simulate_failure()
            if requested:
                events.append({
                    "elapsed_s": elapsed,
                    "type": "event",
                    "kind": "failure_requested",
                    "message": "Requested a worker restart during the K-Means iteration.",
                })

    trial = Experiment(CONFIG, publish)
    recovered, = trial.run()
    metrics = recovered["metrics"]
    if recovered["status"] != "completed":
        raise RuntimeError(f"Recovery experiment failed: {recovered['error']}")
    if not (metrics["worker_failures"] and metrics["interrupted_tasks"]
            and metrics["interrupted_tasks"] == metrics["recovered_tasks"]):
        raise RuntimeError("The experiment did not observe and recover interrupted tasks")
    if reference["result"] != recovered["result"]:
        raise RuntimeError("Recovered results differ from the clean run")
    serialized = json.dumps(recovered["result"], sort_keys=True, separators=(",", ":"))

    return {
        "config": CONFIG,
        "reference": {key: reference[key] for key in ("started", "status", "elapsed_s")},
        "recovery": {key: recovered[key] for key in ("started", "status", "elapsed_s")},
        "task_counts": {
            key: metrics[key]
            for key in ("completed_tasks", "failed_tasks", "worker_failures",
                        "interrupted_tasks", "recovered_tasks")
        },
        "events": events,
        "results_match": True,
        "result_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "result": {
            key: recovered["result"][key]
            for key in ("points", "iterations", "inertia", "cluster_sizes")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/kmeans-recovery.json"))
    output = parser.parse_args().output
    demonstration = {"config": CONFIG, "trials": [demonstrate() for _ in range(3)]}
    output.write_text(json.dumps(demonstration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Three fault-injected runs matched clean results. Saved {output}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
