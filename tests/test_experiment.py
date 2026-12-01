import csv
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from lab.experiment import DEFAULTS, Experiment, comparison_rows, export_csv, export_pdf, load_history


class ExperimentTests(TestCase):
    def test_baselines_require_matching_inputs(self):
        def run(mode, size, elapsed, status="completed", workers=2):
            return dict(id=mode, config={**DEFAULTS, "mode":mode, "size":size,"workers":workers},
                        elapsed_s=elapsed, peak_memory_mb=10, status=status)
        rows = comparison_rows([run("sequential", 100, 3), run("sequential", 100, 5),
                                run("multiprocessing", 100, 2), run("distributed", 200, 2),
                                run("sequential", 100, 100, "failed")])
        self.assertEqual(rows[2]["speedup"], 2)
        self.assertEqual(rows[2]["efficiency"], 1)
        self.assertIsNone(rows[3]["speedup"])
        self.assertIsNone(rows[4]["speedup"])

    def test_uploaded_size_comes_from_the_data(self):
        with tempfile.TemporaryDirectory() as home, patch.dict("os.environ", COMPUTE_LAB_HOME=home):
            path = Path(home) / "points.csv"
            path.write_text("x,y\n0,0\n1,0\n10,10\n", encoding="utf-8")
            run, = Experiment({"algorithm": "kmeans", "repetitions": 1, "clusters": 2, "data_path": str(path)},
                              lambda _: None).run()
            self.assertEqual(run["status"], "completed", run["error"])
            self.assertEqual(run["config"]["workers"], 1)
            self.assertEqual(comparison_rows([run])[0]["size"], 3)

    def test_sequential_normalizes_worker_count(self):
        with tempfile.TemporaryDirectory() as home, patch.dict("os.environ", COMPUTE_LAB_HOME=home):
            run, = Experiment({"algorithm": "kmeans", "mode": "sequential", "workers": 4,
                               "repetitions": 1, "size": 50, "clusters": 2}, lambda _: None).run()
            self.assertEqual(run["status"], "completed", run["error"])
            self.assertEqual(run["config"]["workers"], 1)

    def test_history_and_exports_roundtrip(self):
        with tempfile.TemporaryDirectory() as home, patch.dict("os.environ", COMPUTE_LAB_HOME=home):
            result, = Experiment({"algorithm":"kmeans","repetitions":1,"size":1000}, lambda _: None).run()
            self.assertEqual(result["status"], "completed", result["error"])
            records = load_history()
            self.assertEqual(records[0]["id"], result["id"])
            csv_path, pdf_path = Path(home)/"runs.csv", Path(home)/"runs.pdf"
            export_csv(records, csv_path)
            export_pdf(records, pdf_path)
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(json.loads(row["result"]), result["result"])
            self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF"))
