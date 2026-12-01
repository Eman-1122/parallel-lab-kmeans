import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lab.algorithms import solve


class InlineRuntime:
    def __init__(self):
        self.batches = []

    def map(self, function, items, *, shared=None):
        items = list(items)
        self.batches.append(len(items))
        return [function(item, shared) for item in items]

    def check_cancel(self):
        pass


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def upload(self, name, content):
        path = self.directory / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def run_algorithm(self, algorithm, **settings):
        runtime = InlineRuntime()
        progress = []
        result = solve({"algorithm": algorithm, **settings}, runtime,
                       lambda percent, stage: progress.append(percent))
        self.assertEqual(progress[0], 0)
        self.assertEqual(progress[-1], 100)
        self.assertEqual(progress, sorted(progress))
        self.assertTrue(runtime.batches)
        json.dumps(result, allow_nan=False)
        return result

    def test_kmeans_final_scores_use_final_centers(self):
        path = self.upload("points.csv", "x,y\n0,0\n0,2\n10,10\n10,12\n")
        result = self.run_algorithm("kmeans", data_path=path, clusters=2, chunk_size=1,
                                    seed=42, max_iter=1)
        self.assertEqual(result["points"], 4)
        self.assertEqual(result["dimensions"], 2)
        self.assertEqual(sorted(result["centroids"]), [[0.0, 1.0], [10.0, 11.0]])
        self.assertEqual(result["cluster_sizes"], [2, 2])
        self.assertEqual(result["inertia"], 4.0)
        self.assertFalse(result["converged"])

    def test_kmeans_handles_duplicate_points_and_empty_clusters(self):
        path = self.upload("points.json", '{"points": [[3], [3], [3]]}')
        result = self.run_algorithm("kmeans", data_path=path, clusters=3, chunk_size=2)
        self.assertTrue(result["converged"])
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(result["cluster_sizes"], [3, 0, 0])
        self.assertEqual(result["inertia"], 0)

    def test_kmeans_rejects_invalid_shape_and_cluster_count(self):
        path = self.upload("ragged.csv", "x,y\n0,1,2\n5,7\n")
        with self.assertRaisesRegex(ValueError, "equal length"):
            self.run_algorithm("kmeans", data_path=path)
        with self.assertRaisesRegex(ValueError, "Cluster count"):
            self.run_algorithm("kmeans", size=2, clusters=3)

