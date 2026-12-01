import json
import multiprocessing
import os
import threading
import time
import unittest

from lab.runtime import RunCancelled, Runtime, check_task_cancel


def scale(item, shared):
    return item * shared


def slow_scale(item, shared):
    time.sleep(0.3)
    return scale(item, shared)


def timed_scale(item, shared):
    started = time.perf_counter()
    value = scale(item, shared)
    return value, os.getpid(), started, time.perf_counter()


def wait_until_cancelled(item, shared):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        check_task_cancel()
        time.sleep(0.01)
    raise AssertionError("The task did not get the cancellation signal")


def fail_on_two(item, shared):
    if item == 2:
        raise ValueError("test failure")
    return scale(item, shared)


def slice_sum(array, bounds, shared):
    first, last = bounds
    return float(array[first:last].sum() * shared)


def slow_slice_sum(array, bounds, shared):
    time.sleep(0.15)
    return slice_sum(array, bounds, shared)


class RuntimeTests(unittest.TestCase):
    def test_ordered_maps_across_modes_and_schedulers(self):
        source = list(range(19))
        for mode in ("sequential", "multiprocessing", "distributed"):
            for policy in ("static", "dynamic", "guided"):
                with self.subTest(mode=mode, policy=policy):
                    events = []
                    with Runtime(mode, 2, policy, events.append) as runtime:
                        self.assertEqual(runtime.map(scale, iter(source), shared=3),
                                         [value * 3 for value in source])
                        (value, pid, started, finished), = runtime.map(timed_scale, [4], shared=2)
                        self.assertEqual(value, 8)
                        self.assertEqual(runtime.map(scale, [], shared=1), [])
                        active = runtime.metrics()
                        self.assertEqual(active["active_workers"],
                                         1 if mode == "sequential" else 2)
                        if policy == "static" and mode != "sequential":
                            self.assertEqual(sorted(worker["tasks"] for worker in
                                                    active["workers"].values()), [9, 11])
                    metrics = runtime.metrics()
                    self.assertEqual(metrics["completed_tasks"], 20)
                    self.assertEqual(metrics["failed_tasks"], 0)
                    self.assertEqual(metrics["active_workers"], 0)
                    self.assertEqual(sum(worker["tasks"] for worker in
                                         metrics["workers"].values()), 20)
                    self.assertTrue(any(event["type"] == "metrics" for event in events))
                    self.assertTrue(all("timeline" not in event for event in events))
                    timeline = metrics["timeline"]
                    self.assertTrue(metrics["timeline_clock_aligned"])
                    self.assertEqual([(task["stage"], task["task"]) for task in timeline],
                                     [(1, i) for i in range(1, 20)] + [(2, 1)])
                    for task in timeline:
                        self.assertGreaterEqual(task["start_s"], 0)
                        self.assertGreaterEqual(task["end_s"], task["start_s"])
                        self.assertLessEqual(task["end_s"], active["elapsed_s"])
                        self.assertEqual(metrics["workers"][task["worker"]]["pid"], task["pid"])
                        self.assertEqual(task["retries"], 0)
                    self.assertEqual(timeline[-1]["pid"], pid)
                    self.assertEqual(pid == os.getpid(), mode == "sequential")
                    self.assertLessEqual(timeline[-1]["start_s"] + runtime._started, started + 1e-6)
                    self.assertGreaterEqual(timeline[-1]["end_s"] + runtime._started,
                                            finished - 1e-6)
                    self.assertLessEqual(max(task["end_s"] for task in timeline[:-1]),
                                         timeline[-1]["start_s"])
                    active["timeline"][0]["task"] = -1
                    self.assertEqual(runtime.metrics()["timeline"][0]["task"], 1)
                    if mode == "distributed":
                        self.assertGreaterEqual(metrics["communication_s"], 0)
                    else:
                        self.assertIsNone(metrics["communication_s"])
                    json.dumps(metrics)

    def test_sequential_records_failure_and_completed_tasks(self):
        with Runtime("sequential", 1, "static") as runtime:
            with self.assertRaisesRegex(ValueError, "test failure"):
                runtime.map(fail_on_two, range(4), shared=2)
            self.assertEqual(runtime.metrics()["completed_tasks"], 2)
            self.assertEqual(runtime.metrics()["failed_tasks"], 1)
            self.assertEqual([task["task"] for task in runtime.metrics()["timeline"]], [1, 2])

    def test_cooperative_cancellation(self):
        for mode in ("sequential", "multiprocessing", "distributed"):
            with self.subTest(mode=mode):
                cancelled = threading.Event()
                with Runtime(mode, 1, "dynamic", cancel=cancelled) as runtime:
                    timer = threading.Timer(0.8, cancelled.set)
                    timer.start()
                    try:
                        started = time.monotonic()
                        with self.assertRaises(RunCancelled):
                            runtime.map(wait_until_cancelled, [None])
                        self.assertEqual(runtime.metrics()["failed_tasks"], 0)
                        self.assertEqual(runtime.metrics()["timeline"], [])
                    finally:
                        timer.cancel()
                        timer.join()
                self.assertLess(time.monotonic() - started, 4)

    def test_dask_restores_worker_and_retries_lost_batch(self):
        events = []
        with Runtime("distributed", 2, "static", events.append) as runtime:
            self.assertTrue(runtime.simulate_failure())
            self.assertFalse(runtime.simulate_failure())
            self.assertEqual(runtime.map(slow_scale, range(8), shared=2),
                             [value * 2 for value in range(8)])
        metrics = runtime.metrics()
        self.assertEqual(metrics["completed_tasks"], 8)
        self.assertEqual(metrics["worker_failures"], 1)
        self.assertGreater(metrics["interrupted_tasks"], 0)
        self.assertEqual(metrics["recovered_tasks"], metrics["interrupted_tasks"])
        self.assertEqual([task["task"] for task in metrics["timeline"]], list(range(1, 9)))
        replayed = [task for task in metrics["timeline"] if task["retries"]]
        self.assertEqual(len(replayed), metrics["recovered_tasks"])
        lost = {event["worker"] for event in events if event.get("kind") == "worker_lost"}
        self.assertTrue(all(task["worker"] not in lost for task in replayed))
        kinds = {event.get("kind") for event in events}
        self.assertLessEqual({"failure_injected", "worker_lost", "worker_restarted",
                              "tasks_rescheduled", "tasks_recovered"}, kinds)

    def test_external_scheduler_is_left_running(self):
        from distributed import LocalCluster

        with LocalCluster(n_workers=2, threads_per_worker=1, processes=False,
                          host="127.0.0.1", protocol="tcp",
                          dashboard_address="127.0.0.1:0") as cluster:
            address = cluster.scheduler_address
            with Runtime("distributed", 1, "dynamic", scheduler_address=address) as runtime:
                self.assertFalse(runtime.simulate_failure())
                self.assertEqual(runtime.map(scale, range(4), shared=5), [0, 5, 10, 15])
                metrics = runtime.metrics()
                self.assertEqual(metrics["active_workers"], 1)
                self.assertFalse(metrics["timeline_clock_aligned"])
                self.assertIn("skew", metrics["timeline_clock"])
                self.assertEqual(len(metrics["timeline"]), 4)
                self.assertTrue(all(task["end_s"] >= task["start_s"] for task in metrics["timeline"]))
            self.assertEqual(len(cluster.scheduler_info["workers"]), 2)

    def test_shared_array_across_modes_and_dask_recovery(self):
        import numpy as np

        data = np.arange(200, dtype=np.float64).reshape(100, 2)
        ranges = [(i, min(i + 15, 100)) for i in range(0, 100, 15)]
        expected = [float(data[a:b].sum() * 2.0) for a, b in ranges]
        for mode in ("sequential", "multiprocessing", "distributed"):
            with self.subTest(mode=mode):
                with Runtime(mode, 2, "guided") as runtime:
                    with runtime.share_array(data) as ref:
                        self.assertEqual(runtime.map(slice_sum, ranges, shared=2.0, array=ref), expected)
                        self.assertEqual(runtime.map(slice_sum, ranges, shared=2.0, array=ref), expected)
        # Verify recovery while using a shared array under dynamic scheduling.
        with Runtime("distributed", 2, "dynamic") as runtime:
            with runtime.share_array(data) as ref:
                self.assertTrue(runtime.simulate_failure())
                result = runtime.map(slow_slice_sum, ranges, shared=2.0, array=ref)
                self.assertEqual(result, expected)
            metrics = runtime.metrics()
            self.assertGreaterEqual(metrics["worker_failures"], 1)
            self.assertGreater(metrics["recovered_tasks"], 0)
            self.assertEqual(metrics["interrupted_tasks"], metrics["recovered_tasks"])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
