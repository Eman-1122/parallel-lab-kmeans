"""Check Lloyd's method against matched initial centers, scikit-learn, and edge cases."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from lab.algorithms import _generate_points, _load_points
from lab.experiment import Experiment, MODES


def _sklearn_error(points, seed, clusters, iterations, centroids):
    indices = np.random.default_rng(seed).choice(len(points), clusters, replace=False)
    with threadpool_limits(limits=1):
        fitted = KMeans(
            n_clusters=clusters,
            init=points[indices].copy(),
            n_init=1,
            max_iter=iterations,
            tol=0.0,
            algorithm="lloyd",
        ).fit(points)
    return float(np.max(np.abs(np.asarray(centroids) - fitted.cluster_centers_)))


def compare_case(name, size, clusters, chunk, workers):
    config = dict(algorithm="kmeans", size=size, clusters=clusters, chunk_size=chunk,
                  workers=workers, repetitions=1, seed=42, tolerance=0.0, max_iter=150)
    rows = []
    for mode in MODES:
        record, = Experiment({**config, "mode": mode}, lambda _: None).run()
        assert record["status"] == "completed", record["error"]
        rows.append(record["result"])
    first = rows[0]
    points = _generate_points(size, config["seed"])
    error = _sklearn_error(points, config["seed"], clusters, config["max_iter"], first["centroids"])
    assert all(row == first for row in rows)
    assert sum(first["cluster_sizes"]) == size
    assert error < 1e-8, (name, error)
    return {
        "name": name,
        "passed": True,
        "detail": (
            f"N={size:,}, K={clusters}, workers={workers}, chunk={chunk}. "
            f"All 3 modes agree exactly ({first['iterations']} iter). "
            f"Max center diff vs scikit-learn: {error:.2g}."
        ),
        "max_sklearn_center_error": error,
        "iterations": first["iterations"],
        "cluster_sizes": first["cluster_sizes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=Path("experiments/kmeans-results.jsonl"))
    args = parser.parse_args()
    checks = [
        compare_case("Smallest dataset", 1, 1, 3, 1),
        compare_case("Uneven final chunk", 1003, 5, 64, 2),
        compare_case("One worker", 127, 4, 17, 1),
        compare_case("More workers than chunks", 17, 3, 10, 4),
    ]
    rows = [json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines() if line.strip()]
    for group, size in [("scale", 1_000_000), ("delivery", 100_000)]:
        matched = [r for r in rows if r["group"] == group and r["result"]["points"] == size]
        assert len(matched) == 9 and {r["config"]["mode"] for r in matched} == set(MODES)
        first = matched[0]["result"]
        cfg = matched[0]["config"]
        assert all(r["result"] == first for r in matched)
        assert sum(first["cluster_sizes"]) == size
        if group == "delivery":
            points = _load_points(Path(cfg["data_path"]), lambda: None)
        else:
            points = _generate_points(size, cfg["seed"])
        error = _sklearn_error(points, cfg["seed"], cfg["clusters"], first["iterations"], first["centroids"])
        assert error < 1e-8, (group, error)
        checks.append({
            "name": "Largest generated input" if group == "scale" else "Delivery upload",
            "passed": True,
            "detail": (
                f"N={size:,}, K={cfg['clusters']}. All 9 runs across 3 modes identical "
                f"({first['iterations']} iter, sum(counts)={size:,}). "
                f"Max center diff vs scikit-learn: {error:.2g}."
            ),
            "max_sklearn_center_error": error,
            "iterations": first["iterations"],
            "cluster_sizes": first["cluster_sizes"],
        })
    output = Path("experiments/kmeans-checks.json")
    output.write_text(json.dumps({"checks": checks}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(checks)} checks passed.")


if __name__ == "__main__":
    main()
