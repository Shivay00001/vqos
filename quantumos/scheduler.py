"""Quantum job scheduler: the OS process queue for quantum programs.

Jobs are submitted with a priority, queued, executed in priority order
(higher number = higher priority, FIFO within a priority), and their
status/results are tracked like OS processes.
"""

import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

log = logging.getLogger("quantumos.scheduler")


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class Job:
    job_id: int
    name: str
    circuit: object  # QuantumCircuit (kept untyped to avoid import cycle)
    shots: int
    priority: int
    backend: str  # "simulator" | "ibm"
    status: JobStatus = JobStatus.QUEUED
    result: dict = field(default_factory=dict)
    error: str = ""
    submitted_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0


class JobScheduler:
    """Priority job queue with synchronous drain and optional auto-worker."""

    def __init__(self, kernel, hardware=None, history=None):
        self.kernel = kernel
        self.hardware = hardware
        self.history = history  # optional JobHistory: recorded on completion
        self._jobs = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._auto_thread = None
        self._auto_stop = threading.Event()

    # ---- submission ----
    def submit(self, circuit, name="job", shots=None, priority=0, backend="simulator", noise_model=None):
        if backend == "ibm" and (self.hardware is None or not self.hardware.is_configured()):
            raise RuntimeError(
                "IBM backend requested but no IBM Quantum token is configured — refusing to "
                "queue a job that could never reach a QPU. Get a free token at quantum.ibm.com, "
                "then run: qos hardware save-token <TOKEN>  (or set QUANTUMOS_IBM_TOKEN)."
            )
        job = Job(
            job_id=next(self._ids),
            name=name,
            circuit=circuit,
            shots=shots or self.kernel.default_shots,
            priority=priority,
            backend=backend,
        )
        job.noise_model = noise_model
        with self._lock:
            self._jobs[job.job_id] = job
        log.info("job #%d '%s' queued (priority=%d, backend=%s)", job.job_id, name, priority, backend)
        return job.job_id

    def _pending(self):
        with self._lock:
            pending = [j for j in self._jobs.values() if j.status == JobStatus.QUEUED]
        # higher priority first, then FIFO
        pending.sort(key=lambda j: (-j.priority, j.job_id))
        return pending

    def _execute(self, job):
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        try:
            if job.backend == "ibm":
                result = self.hardware.submit(job.circuit, shots=job.shots)
            else:
                result = self.kernel.run(job.circuit, shots=job.shots, noise_model=getattr(job, "noise_model", None))
            # Backend provenance is mandatory on every result: a result must
            # never be mistaken for coming from real hardware when it did not.
            result.setdefault("backend", job.backend)
            result.setdefault("real_hardware", job.backend == "ibm")
            job.result = result
            job.status = JobStatus.DONE if result.get("ok") else JobStatus.FAILED
            job.error = result.get("error", "")
        except Exception as exc:  # noqa: BLE001
            log.exception("job #%d crashed", job.job_id)
            job.status = JobStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = {"ok": False, "error": job.error}
        job.finished_at = time.time()
        if self.history is not None:
            try:
                self.history.record(job)
            except Exception:  # history must never break execution
                log.exception("job history record failed for #%d", job.job_id)

    def process_next(self):
        """Run the single highest-priority queued job. Returns job_id or None."""
        pending = self._pending()
        if not pending:
            return None
        self._execute(pending[0])
        return pending[0].job_id

    def drain(self):
        """Run every queued job. Returns list of finished job ids."""
        done = []
        while True:
            jid = self.process_next()
            if jid is None:
                break
            done.append(jid)
        return done

    def cancel(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"no such job: {job_id}")
            if job.status != JobStatus.QUEUED:
                raise RuntimeError(f"job #{job_id} is {job.status}, only QUEUED jobs can cancel")
            job.status = JobStatus.CANCELLED
        log.info("job #%d cancelled", job_id)

    # ---- inspection ----
    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"no such job: {job_id}")
        return job

    def list(self, status=None):
        with self._lock:
            jobs = list(self._jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        return sorted(jobs, key=lambda j: j.job_id)

    def wait(self, job_id, timeout=600):
        """Block until a job finishes (used with the auto-worker)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.get(job_id).status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED):
                return self.get(job_id)
            time.sleep(0.2)
        raise TimeoutError(f"job #{job_id} did not finish in {timeout}s")

    # ---- optional background worker ----
    def start_auto_worker(self, poll_s=0.5):
        if self._auto_thread and self._auto_thread.is_alive():
            return
        self._auto_stop.clear()

        def _loop():
            while not self._auto_stop.is_set():
                try:
                    self.process_next()
                except Exception:  # noqa: BLE001
                    log.exception("auto worker error")
                self._auto_stop.wait(poll_s)

        self._auto_thread = threading.Thread(target=_loop, daemon=True, name="qos-scheduler")
        self._auto_thread.start()
        log.info("scheduler auto-worker started")

    def stop_auto_worker(self):
        self._auto_stop.set()
        if self._auto_thread:
            self._auto_thread.join(timeout=5)
