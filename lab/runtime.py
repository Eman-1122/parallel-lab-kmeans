"""Ordered chunk execution and per-run worker accounting."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count, islice
import logging
import multiprocessing as mp
from operator import itemgetter
import os
import threading
from time import monotonic, perf_counter, sleep, time
from uuid import uuid4

from threadpoolctl import threadpool_limits


class RunCancelled(Exception):
    """The experiment's cancellation flag was set."""


CancelledError = RunCancelled

_task_cancel = ContextVar("task_cancel", default=None)
_process_cancel = None
_process_stage = None
_process_payload = None
_dask_cancel_poll = threading.local()


def check_task_cancel():
    """Let a chunk yield to cancellation at a safe checkpoint."""
    check = _task_cancel.get()
    if check is not None and check():
        raise RunCancelled("Experiment cancelled")


@dataclass
class _BatchResult:
    values: list
    timings: list
    pid: int
    worker: str | None = None
    error: Exception | None = None


@dataclass
class _Batch:
    start: int
    stop: int
    retries: int = 0

    @property
    def size(self):
        return self.stop - self.start


def _execute_batch(fn, items, shared, is_cancelled, clock_origin, worker=None):
    token = _task_cancel.set(is_cancelled)
    result = _BatchResult([], [], os.getpid(), worker)
    try:
        for item in items:
            check_task_cancel()
            started = perf_counter()
            try:
                result.values.append(fn(item, shared))
            except RunCancelled:
                raise
            except Exception as error:
                result.error = error
                break
            finally:
                result.timings.append((started - clock_origin, perf_counter() - started))
        return result
    finally:
        _task_cancel.reset(token)


def _initialize_process(cancel):
    global _process_cancel
    _process_cancel = cancel


def _process_batch(stage, payload, items, clock_origin):
    global _process_stage, _process_payload
    if stage != _process_stage:
        _process_stage = stage
        _process_payload = payload
    fn, shared = _process_payload
    with threadpool_limits(limits=1):
        return _execute_batch(fn, items, shared, _process_cancel.is_set, clock_origin)


def _identity(value):
    return value


def _dask_batch(payload, items, cancel_name, clock_origin, external):
    from distributed import Event, get_worker

    def is_cancelled():
        poll = _dask_cancel_poll
        now = monotonic()
        if getattr(poll, "name", None) != cancel_name or now >= poll.next_check:
            poll.name = cancel_name
            poll.cancelled = Event(cancel_name).is_set()
            poll.next_check = now + 0.1
        return poll.cancelled

    fn, shared = payload
    if external:
        # Translate the driver's epoch origin to this worker's performance counter.
        clock_origin += perf_counter() - time()
    with threadpool_limits(limits=1):
        return _execute_batch(fn, items, shared, is_cancelled, clock_origin, get_worker().address)


class Runtime:
    """Run ordered maps through a shared execution backend.

    The driver owns execution and invokes the telemetry callback. Cancellation
    and failure requests can arrive from another thread.
    """

    def __init__(self, mode, workers, scheduling, emit=None, cancel=None, scheduler_address=""):
        if mode not in {"sequential", "multiprocessing", "distributed"}:
            raise ValueError(f"Unknown execution mode: {mode}")
        if scheduling not in {"static", "dynamic", "guided"}:
            raise ValueError(f"Unknown scheduling policy: {scheduling}")
        if workers < 1:
            raise ValueError("At least one worker is required")
        self.mode = mode
        self.worker_count = 1 if mode == "sequential" else workers
        self.scheduling = scheduling
        self.scheduler_address = (scheduler_address or "").strip()
        self._emit = emit if emit is not None else lambda event: None
        self._cancel = cancel if cancel is not None else threading.Event()
        self._worker_cancel = None
        self._cancel_signalled = False
        self._cluster = None
        self._client = None
        self._pools = {}
        self._restart_pool = None
        self._restart = None
        self._restart_worker = None
        self._dask_worker_names = {}
        self._fault_requested = False
        self._fault_queued = False
        self._active = False
        self._lock = threading.Lock()
        self._participants = []
        self._workers = {}
        self._available = set()
        self._busy = set()
        self._started = None
        self._stopped = None
        self._timeline = []
        self._timeline_clock_aligned = mode != "distributed" or not self.scheduler_address
        self._timeline_origin = None
        self._stage = 0
        self._prefix = f"lab-{uuid4().hex}-"
        self._run_keys = count()
        self._next_emit = 0.0
        self._next_worker_poll = 0.0
        self._summary = {
            "completed_tasks": 0,
            "failed_tasks": 0,
            "stage_completed_tasks": 0,
            "stage_total_tasks": 0,
            "worker_failures": 0,
            "interrupted_tasks": 0,
            "recovered_tasks": 0,
            "startup_s": 0.0,
            "task_time_s": 0.0,
            "max_task_s": 0.0,
            "dispatch_s": 0.0,
            "result_collection_s": 0.0,
            "communication_s": 0.0 if mode == "distributed" else None,
        }

    def __enter__(self):
        self._started = perf_counter()
        self._timeline_origin = self._started if self._timeline_clock_aligned else time()
        try:
            self.check_cancel()
            if self.mode == "sequential":
                self._participants = ["main"]
                self._update_workers(self._participants)
            elif self.mode == "multiprocessing":
                context = mp.get_context("spawn")
                self._worker_cancel = context.Event()
                self._participants = [
                    f"process-{index + 1}" for index in range(self.worker_count)
                ]
                self._pools = {
                    worker: ProcessPoolExecutor(
                        max_workers=1,
                        mp_context=context,
                        initializer=_initialize_process,
                        initargs=(self._worker_cancel,),
                    )
                    for worker in self._participants
                }
            else:
                self._start_dask()
            self.check_cancel()
            with self._lock:
                self._active = True
                self._summary["startup_s"] = perf_counter() - self._started
            self._emit_metrics(force=True)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _start_dask(self):
        from distributed import Client, Event, LocalCluster

        if self.scheduler_address:
            self._client = Client(self.scheduler_address, set_as_default=False, timeout=15)
        else:
            self._cluster = LocalCluster(
                n_workers=0,
                threads_per_worker=1,
                processes=True,
                host="127.0.0.1",
                dashboard_address="127.0.0.1:0",
                silence_logs=logging.CRITICAL,
            )
            self._client = Client(self._cluster, set_as_default=False)
            self._cluster.scale(self.worker_count)
        self._worker_cancel = Event(self._prefix + "cancel", client=self._client)
        deadline = monotonic() + 20
        while True:
            self.check_cancel()
            self._poll_dask_workers(force=True)
            if len(self._participants) == self.worker_count:
                break
            if monotonic() >= deadline:
                raise TimeoutError(f"Only {len(self._participants)} of {self.worker_count} "
                                   "requested Dask workers connected within 20 seconds")
            sleep(0.1)
        self._client.get_task_stream()

    def close(self):
        with self._lock:
            self._active = False
            if self._fault_queued and self._restart is None:
                self._fault_queued = False
                self._fault_requested = False
                fault_skipped = True
            else:
                fault_skipped = False
        if fault_skipped:
            self._event("Worker failure request expired before a worker had assigned work.")
        try:
            if self._restart_pool is not None:
                self._restart_pool.shutdown(wait=True)
                self._observe_restart()
                self._restart_pool = None
            for pool in self._pools.values():
                pool.shutdown(wait=True, cancel_futures=True)
            self._pools.clear()
            if self._client is not None:
                self._client.close()
                self._client = None
        finally:
            try:
                if self._cluster is not None:
                    self._cluster.close()
                    self._cluster = None
            finally:
                self._update_workers([], stopped=True)
                self._stopped = perf_counter()
        self._emit_metrics(force=True)

    def check_cancel(self):
        if self._cancel.is_set():
            if self._worker_cancel is not None and not self._cancel_signalled:
                self._worker_cancel.set()
                self._cancel_signalled = True
            raise RunCancelled("Experiment cancelled")

    def simulate_failure(self):
        """Queue a restart of a worker running a batch in the local cluster."""
        with self._lock:
            if not self._active or self._cluster is None or self._fault_queued:
                return False
            self._fault_requested = True
            self._fault_queued = True
            return True

    def metrics(self, *, include_timeline=True):
        """Return a JSON-serializable snapshot, including completed tasks by default."""
        with self._lock:
            result = self._summary.copy()
            result["workers"] = {
                name: {**data, "status": "busy" if name in self._busy else data["status"]}
                for name, data in self._workers.items()
            }
            result["active_workers"] = len(self._available)
            result["busy_workers"] = len(self._busy)
            result["requested_workers"] = self.worker_count
            timeline = self._timeline.copy() if include_timeline else None
        if timeline is not None:
            timeline.sort(key=itemgetter("stage", "task"))
            result["timeline"] = [task.copy() for task in timeline]
        result["timeline_clock_aligned"] = self._timeline_clock_aligned
        result["timeline_clock"] = (
            "Seconds since runtime entry on the shared machine performance counter"
            if self._timeline_clock_aligned else
            "Seconds since driver runtime entry using wall-clock placement and worker "
            "monotonic durations. Clock skew can shift remote worker positions."
        )
        end = self._stopped if self._stopped is not None else perf_counter()
        result["elapsed_s"] = end - self._started if self._started is not None else 0.0
        finished = result["completed_tasks"] + result["failed_tasks"]
        result["average_task_s"] = result["task_time_s"] / finished if finished else 0.0
        result["overhead_s"] = result["dispatch_s"] + result["result_collection_s"]
        result["communication_measurement"] = (
            "Dask task-stream worker dependency transfers, excluding client traffic"
            if self.mode == "distributed" else None
        )
        result["overhead_measurement"] = "Driver time in task submission and result collection"
        return result

    def _emit_metrics(self, *, force=False):
        now = monotonic()
        if force or now >= self._next_emit:
            self._next_emit = now + 0.2
            self._emit({"type": "metrics", **self.metrics(include_timeline=False)})

    def _event(self, message, **details):
        self._emit({"type": "event", "message": message, **details})

    def _update_workers(self, participants, *, stopped=False):
        current = set(participants)
        with self._lock:
            lost = self._available - current
            for worker in lost:
                self._workers[worker]["status"] = "stopped" if stopped else "lost"
            for worker in current:
                entry = self._workers.setdefault(worker, {"busy_s": 0.0, "tasks": 0, "failed_tasks": 0})
                entry["status"] = "ready"
            self._available = current
            self._busy.intersection_update(current)
            if not stopped:
                self._summary["worker_failures"] += len(lost)
        for worker in sorted(lost) if not stopped else ():
            self._event(f"Detected loss of Dask worker {worker}.", kind="worker_lost",
                        worker=worker)

    def _poll_dask_workers(self, *, force=False):
        now = monotonic()
        if not force and now < self._next_worker_poll:
            return
        self._next_worker_poll = now + 0.2
        current = self._client.scheduler_info(n_workers=-1)["workers"]
        self._dask_worker_names = {address: data["name"] for address, data in current.items()}
        participants = [worker for worker in self._participants if worker in current]
        participants.extend(worker for worker in sorted(current) if worker not in participants)
        self._participants = participants[:self.worker_count]
        self._update_workers(self._participants)

    def _set_busy(self, workers):
        with self._lock:
            self._busy = self._available.intersection(workers)

    def _try_failure(self, jobs):
        with self._lock:
            requested = self._fault_requested
        if not requested or not jobs:
            return
        processing = self._client.processing()
        for worker, (future, batch) in jobs.items():
            if future.key in processing.get(worker, ()):
                self._event(
                    f"Simulating failure on Dask worker {worker} with an assigned batch "
                    f"of {batch.size} task(s).",
                    kind="failure_injected",
                    worker=worker,
                    tasks=batch.size,
                )
                with self._lock:
                    self._fault_requested = False
                if self._restart_pool is None:
                    self._restart_pool = ThreadPoolExecutor(max_workers=1)
                self._restart_worker = worker, self._dask_worker_names.get(worker)
                self._restart = self._restart_pool.submit(
                    self._client.restart_workers, [worker], timeout=12, raise_for_error=False
                )
                return

    def _observe_restart(self):
        if self._restart is None or not self._restart.done():
            return
        worker, name = self._restart_worker
        try:
            status = self._restart.result().get(worker)
            if status == "OK":
                self._poll_dask_workers(force=True)
                replacement = next(
                    (address for address, current in self._dask_worker_names.items()
                     if current == name), None
                )
                self._event(f"The Dask nanny restored a worker to replace {worker}.",
                            kind="worker_restarted", worker=worker, replacement=replacement)
            else:
                self._event(f"Dask reported restart status {status!r} for worker {worker}.",
                            kind="restart_failed", worker=worker)
        except Exception as error:
            self._event(f"Worker restart failed for {worker}: {error}",
                        kind="restart_failed", worker=worker)
        finally:
            self._restart = None
            self._restart_worker = None
            with self._lock:
                self._fault_queued = False

    def _record(self, worker, batch, outcome, results):
        completed = len(outcome.values)
        results[batch.start:batch.start + completed] = outcome.values
        worker = outcome.worker or worker
        elapsed = sum(duration for _, duration in outcome.timings)
        longest = max((duration for _, duration in outcome.timings), default=0.0)
        timeline = [
            {
                "stage": self._stage,
                "task": task,
                "worker": worker,
                "pid": outcome.pid,
                "start_s": start,
                "end_s": start + duration,
                "retries": batch.retries,
            }
            for task, (start, duration) in enumerate(
                islice(outcome.timings, completed), start=batch.start + 1
            )
        ]
        with self._lock:
            entry = self._workers[worker]
            entry["busy_s"] += elapsed
            entry["tasks"] += completed
            entry["failed_tasks"] += int(outcome.error is not None)
            entry["pid"] = outcome.pid
            self._timeline.extend(timeline)
            self._summary["completed_tasks"] += completed
            self._summary["stage_completed_tasks"] += completed
            self._summary["failed_tasks"] += int(outcome.error is not None)
            self._summary["task_time_s"] += elapsed
            self._summary["max_task_s"] = max(
                self._summary["max_task_s"], longest
            )
            if batch.retries:
                self._summary["recovered_tasks"] += completed
        if batch.retries and completed:
            self._event(
                f"Recovered {completed} task(s) on Dask worker {worker}.",
                kind="tasks_recovered",
                worker=worker,
                tasks=completed,
            )
        if outcome.error is not None:
            raise outcome.error

    def _submit(self, worker, batch, sequence, payload, initialized):
        chunk = sequence[batch.start:batch.stop]
        started = perf_counter()
        try:
            if self.mode == "multiprocessing":
                future = self._pools[worker].submit(
                    _process_batch,
                    self._stage,
                    payload if worker not in initialized else None,
                    chunk,
                    self._timeline_origin,
                )
                initialized.add(worker)
                self._update_workers(initialized | self._available)
                return future
            return self._client.submit(
                _dask_batch,
                payload,
                chunk,
                self._prefix + "cancel",
                self._timeline_origin,
                not self._timeline_clock_aligned,
                workers=[worker],
                key=self._prefix + f"batch-{next(self._run_keys)}",
            )
        finally:
            with self._lock:
                self._summary["dispatch_s"] += perf_counter() - started

    def _result(self, future, batch, worker):
        started = perf_counter()
        try:
            if self.mode == "distributed":
                return future.result(timeout=0.25)
            return future.result()
        except RunCancelled:
            raise
        except TimeoutError:
            if self.mode == "distributed" and future.status != "error":
                return None
            with self._lock:
                self._workers[worker]["failed_tasks"] += batch.size
                self._summary["failed_tasks"] += batch.size
            raise
        except Exception:
            with self._lock:
                self._workers[worker]["failed_tasks"] += batch.size
                self._summary["failed_tasks"] += batch.size
            raise
        finally:
            with self._lock:
                self._summary["result_collection_s"] += perf_counter() - started

    def _parallel_map(self, fn, sequence, shared, results):
        distributed = self.mode == "distributed"
        payload = (fn, shared)
        if distributed:
            from distributed import get_task_stream
            stream = get_task_stream(client=self._client)
            stream.__enter__()
            started = perf_counter()
            payload = self._client.submit(
                _identity, payload, key=self._prefix + f"stage-{self._stage}"
            )
            with self._lock:
                self._summary["dispatch_s"] += perf_counter() - started

        wake = threading.Event()
        jobs = {}
        retry = deque()
        initialized = set()
        cursor = 0
        missing_since = None

        def launch(worker, batch):
            future = self._submit(worker, batch, sequence, payload, initialized)
            future.add_done_callback(lambda _: wake.set())
            jobs[worker] = future, batch

        try:
            while cursor < len(sequence) or jobs or retry:
                wake.clear()
                self.check_cancel()
                if distributed:
                    self._observe_restart()
                    self._poll_dask_workers()
                progressed = False
                for worker, (future, batch) in list(jobs.items()):
                    if future.done():
                        outcome = self._result(future, batch, worker)
                        if outcome is not None:
                            del jobs[worker]
                            if distributed:
                                future.release()
                            self._record(worker, batch, outcome, results)
                            progressed = True
                            continue
                    if distributed and worker not in self._available:
                        del jobs[worker]
                        future.release()
                        with self._lock:
                            self._summary["interrupted_tasks"] += batch.size
                        if batch.retries == 3:
                            with self._lock:
                                self._workers[worker]["failed_tasks"] += batch.size
                                self._summary["failed_tasks"] += batch.size
                            self._event(
                                f"Recovery attempts exhausted for {batch.size} task(s) from {worker}.",
                                kind="recovery_exhausted",
                                worker=worker,
                                tasks=batch.size,
                            )
                            raise RuntimeError("Dask batch lost after three rescheduling attempts")
                        batch.retries += 1
                        retry.append(batch)
                        self._event(
                            f"Queued {batch.size} unfinished task(s) from {worker} for rescheduling.",
                            kind="tasks_rescheduled",
                            worker=worker,
                            tasks=batch.size,
                        )
                        progressed = True

                slots = [worker for worker in self._participants if worker not in jobs]
                for index, worker in enumerate(slots):
                    if retry:
                        launch(worker, retry.popleft())
                    elif cursor < len(sequence):
                        remaining = len(sequence) - cursor
                        if self.scheduling == "static":
                            divisor = len(slots) - index
                        elif self.scheduling == "guided":
                            divisor = 2 * self.worker_count
                        else:
                            divisor = remaining
                        stop = cursor + (remaining + divisor - 1) // divisor
                        launch(worker, _Batch(cursor, stop))
                        cursor = stop
                    else:
                        break
                    progressed = True

                if distributed:
                    self._try_failure(jobs)
                    if self._participants:
                        missing_since = None
                    elif missing_since is None:
                        missing_since = monotonic()
                    elif monotonic() - missing_since >= 20:
                        raise RuntimeError("No Dask workers available after 20 seconds")
                self._set_busy(jobs)
                self._emit_metrics()
                if not progressed:
                    wake.wait(0.05)
        finally:
            self._set_busy(())
            if distributed:
                for future, _ in jobs.values():
                    future.release()
                payload.release()
                self._collect_transfers(stream)
            else:
                for future, _ in jobs.values():
                    future.cancel()

    def _collect_transfers(self, stream):
        if self._cancel_signalled:
            return
        try:
            stream.__exit__(None, None, None)
            events = stream.data
        except Exception:
            with self._lock:
                self._summary["communication_s"] = None
            return
        elapsed = sum(
            phase["stop"] - phase["start"]
            for event in events
            if str(event["key"]).startswith(self._prefix)
            for phase in event.get("startstops", ())
            if phase["action"] == "transfer"
        )
        with self._lock:
            if self._summary["communication_s"] is not None:
                self._summary["communication_s"] += elapsed

    def map(self, fn, items, *, shared=None):
        """Apply fn(item, shared) to each item, preserving input order."""
        if not self._active:
            raise RuntimeError("Use Runtime as a context manager before mapping")
        self.check_cancel()
        sequence = list(items)
        results = [None] * len(sequence)
        self._stage += 1
        with self._lock:
            self._summary["stage_total_tasks"] = len(sequence)
            self._summary["stage_completed_tasks"] = 0
        if sequence:
            if self.mode == "sequential":
                self._set_busy(("main",))
                try:
                    with threadpool_limits(limits=1):
                        for index, item in enumerate(sequence):
                            self.check_cancel()
                            outcome = _execute_batch(
                                fn, (item,), shared, self._cancel.is_set, self._timeline_origin
                            )
                            self._record("main", _Batch(index, index + 1), outcome, results)
                            self._emit_metrics()
                finally:
                    self._set_busy(())
            else:
                self._parallel_map(fn, sequence, shared, results)
        self._emit_metrics(force=True)
        return results
