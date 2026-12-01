"""Deterministic, chunked workloads for the three execution modes."""

import csv
import json
import math
from array import array
from pathlib import Path

import numpy as np

from .runtime import check_task_cancel


def _integer(value, name, minimum=1):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer of at least {minimum}.") from None
    if isinstance(value, bool) or number < minimum or (
        not isinstance(value, str) and number != value
    ):
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return number


def _real(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number.") from None
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _ranges(size, chunk_size):
    return [(first, min(first + chunk_size, size)) for first in range(0, size, chunk_size)]


def _rows(path, check_cancel):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if line % 4096 == 0:
                check_cancel()
            if any(cell.strip() for cell in row):
                yield [cell.strip() for cell in row]


def _json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _is_number(value):
    try:
        float(value)
    except ValueError:
        return False
    return True


def _load_points(path, check_cancel):
    if path.suffix.lower() == ".json":
        content = _json(path)
        if isinstance(content, dict):
            content = content.get("points")
        try:
            points = np.asarray(content, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Point data must contain rows of numbers of equal length.") from None
    else:
        values = array("d")
        dimensions = 0
        for line, row in enumerate(_rows(path, check_cancel), 1):
            if line == 1:
                dimensions = len(row)
                if all(cell and not _is_number(cell) for cell in row):
                    continue
            if len(row) != dimensions:
                raise ValueError("Point data must contain rows of numbers of equal length.")
            values.extend(_real(cell, f"Coordinate in row {line}") for cell in row)
        if not values:
            raise ValueError("Point data must contain at least one row of coordinates.")
        points = np.asarray(values).reshape(-1, dimensions)
    if points.ndim != 2 or min(points.shape) < 1 or not np.isfinite(points).all():
        raise ValueError("Point data must contain finite coordinates in a rectangular table.")
    return points


def _generate_points(size, seed):
    generator = np.random.default_rng(seed)
    centers = np.array([[-9.0, -7.0], [-7.0, 7.0], [0.0, 0.0], [7.0, -7.0], [9.0, 7.0]])
    points = centers[generator.integers(len(centers), size=size)]
    points += generator.normal(0.0, 1.4, (size, 2))
    return points


def _assign_points(points, centers):
    labels = np.zeros(len(points), dtype=np.intp)
    nearest = np.full(len(points), np.inf)
    with np.errstate(over="raise", invalid="raise"):
        for label, center in enumerate(centers):
            check_task_cancel()
            difference = points - center
            squared_distance = np.einsum("ij,ij->i", difference, difference)
            closer = squared_distance < nearest
            labels[closer] = label
            nearest[closer] = squared_distance[closer]
        counts = np.bincount(labels, minlength=len(centers))
        sums = np.column_stack([
            np.bincount(labels, weights=column, minlength=len(centers))
            for column in points.T
        ])
        return counts, sums, float(nearest.sum())


def _assign_slice(points, bounds, centers):
    first, last = bounds
    return _assign_points(points[first:last], centers)


def _kmeans(config, path, seed, chunk_size, rt, progress):
    if path:
        points = _load_points(path, rt.check_cancel)
    else:
        size = _integer(config.get("size", 10_000), "Point count")
        points = _generate_points(size, seed)
    count = _integer(config.get("clusters", 5), "Cluster count")
    if count > len(points):
        raise ValueError("Cluster count cannot exceed the number of points.")
    max_iterations = _integer(config.get("max_iter", 30), "Maximum iterations")
    tolerance = _real(config.get("tolerance", 1e-4), "Tolerance")
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative.")

    generator = np.random.default_rng(seed)
    centers = points[generator.choice(len(points), count, replace=False)].copy()
    ranges = _ranges(len(points), chunk_size)
    use_shared = hasattr(rt, "share_array")
    chunks = None if use_shared else [points[first:last] for first, last in ranges]
    converged = False
    unchanged = False

    def run_iterations(data_ref=None):
        nonlocal centers, converged, unchanged
        assignments = None
        counts = None
        for iteration in range(1, max_iterations + 1):
            rt.check_cancel()
            progress(5 + 85 * (iteration - 1) / max_iterations, f"K-Means iteration {iteration}")
            if data_ref is not None:
                assignments = rt.map(_assign_slice, ranges, shared=centers, array=data_ref)
            else:
                assignments = rt.map(_assign_points, chunks, shared=centers)
            counts = np.sum([part[0] for part in assignments], axis=0)
            with np.errstate(over="raise", invalid="raise"):
                sums = np.sum([part[1] for part in assignments], axis=0)
                updated = centers.copy()
                np.divide(sums, counts[:, None], out=updated, where=counts[:, None] != 0)
                shift = float(np.linalg.norm(updated - centers, axis=1).max())
            unchanged = np.array_equal(updated, centers)
            centers = updated
            if shift <= tolerance:
                converged = True
                break

        if not unchanged:
            progress(93, "Scoring final cluster assignments")
            if data_ref is not None:
                assignments = rt.map(_assign_slice, ranges, shared=centers, array=data_ref)
            else:
                assignments = rt.map(_assign_points, chunks, shared=centers)
            counts = np.sum([part[0] for part in assignments], axis=0)
        return iteration, assignments, counts

    if use_shared:
        with rt.share_array(points) as data_ref:
            iteration, assignments, counts = run_iterations(data_ref)
    else:
        iteration, assignments, counts = run_iterations()
    inertia = math.fsum(part[2] for part in assignments)
    if not math.isfinite(inertia):
        raise ValueError("The point coordinates produce an unrepresentable clustering error.")
    return {
        "points": len(points), "dimensions": points.shape[1], "clusters": count,
        "iterations": iteration, "converged": converged, "inertia": inertia,
        "mean_squared_distance": inertia / len(points), "centroids": centers.tolist(),
        "cluster_sizes": counts.tolist(),
    }


def solve(config, rt, progress):
    """Execute an algorithm and return a JSON-friendly result summary."""
    algorithm = config.get("algorithm")
    seed = _integer(config.get("seed", 42), "Seed", 0)
    chunk_size = _integer(config.get("chunk_size", 10_000), "Chunk size")
    path = Path(config["data_path"]) if config.get("data_path") else None
    if path and path.suffix.lower() not in {".csv", ".json"}:
        raise ValueError("Upload a CSV or JSON dataset.")
    rt.check_cancel()
    progress(0, "Loading dataset" if path else "Preparing synthetic data")
    try:
        if algorithm != "kmeans":
            raise ValueError("This application implements K-Means clustering.")
        result = _kmeans(config, path, seed, chunk_size, rt, progress)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("The input produces results outside the supported numeric range.") from error
    rt.check_cancel()
    progress(100, "Computation complete")
    return {"algorithm": algorithm, **result}
