"""Controlled load-balance comparison using one K-Means assignment step."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from lab.algorithms import _assign_points
from lab.experiment import POLICIES
from lab.runtime import Runtime


def main():
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(7, 2))
    chunks = [rng.normal(size=(200_000 if i < 8 else 200, 2)) for i in range(32)]
    rows = []
    reference = None
    for policy in POLICIES:
        for repeat in range(1, 4):
            start = perf_counter()
            with Runtime("multiprocessing", 4, policy) as rt:
                partials = rt.map(_assign_points, chunks, shared=centers)
            elapsed = perf_counter() - start
            counts = sum(p[0] for p in partials)
            inertia = sum(p[2] for p in partials)
            if reference is None:
                reference = (counts.tolist(), inertia)
            assert reference == (counts.tolist(), inertia)
            metrics = rt.metrics()
            rows.append(dict(policy=policy, repeat=repeat, elapsed_s=elapsed,
                             total_points=int(sum(counts)), inertia=inertia, workers=metrics["workers"],
                             timeline=metrics["timeline"]))
    Path("experiments/kmeans-balance.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
