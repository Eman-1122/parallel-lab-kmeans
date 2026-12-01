"""Reproduce the K-Means performance study from the project root."""

import argparse
import json
from pathlib import Path

from lab.experiment import Experiment, MODES, POLICIES


def cases():
    base = dict(algorithm="kmeans", scheduling="guided", workers=2, clusters=4,
                size=100_000, chunk_size=10_000, seed=42, repetitions=1)
    for mode in MODES:
        config = {**base, "mode": mode}
        for size in (10_000, 100_000, 1_000_000):
            yield "scale", {**config, "size": size}
        for k in (3, 7):
            yield "clusters", {**config, "clusters": k}
        yield "delivery", {**config, "clusters": 7, "data_path": "datasets/delivery-points.csv"}
    for mode in ("multiprocessing", "distributed"):
        for workers in (1, 4):
            yield "workers", {**base, "mode": mode, "workers": workers, "size": 1_000_000}
    for chunk in (100, 1000, 10_000, 50_000):
        yield "chunks", {**base, "mode": "distributed", "chunk_size": chunk}
    for policy in POLICIES:
        yield "schedule", {**base, "mode": "multiprocessing", "size": 1_000_000,
                           "workers": 4, "chunk_size": 25_000, "scheduling": policy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/kmeans-results.jsonl"))
    parser.add_argument("--group", action="append")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = []
    if args.output.is_file():
        previous = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    for group, config in cases():
        if args.group and group not in args.group:
            continue
        done = {r["repeat"] for r in previous if r["group"] == group and
                all(r["config"].get(key) == val for key, val in config.items())}
        for repeat in range(1, 4):
            if repeat in done:
                continue
            record, = Experiment(config, lambda _: None).run()
            if record["status"] != "completed":
                raise RuntimeError(record["error"])
            if len(record["metrics"].get("timeline", [])) != record["metrics"]["completed_tasks"]:
                raise RuntimeError("A published result must contain a complete task timeline.")
            record.update(group=group, repeat=repeat)
            with args.output.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            print(group, config["mode"], config["size"], repeat, round(record["elapsed_s"], 3), flush=True)


if __name__ == "__main__":
    main()
