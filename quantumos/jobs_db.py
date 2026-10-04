"""Persistent job history: every QuantumOS job recorded in SQLite.

Each record keeps: job id, name, timestamps, backend + provenance
(simulator vs real QPU), status, shots, qubit count, the circuit (QASM),
and the result counts (JSON). Queryable from Python and from the CLI
(`qos.py jobs list` / `qos.py jobs show <id>`).
"""

import json
import logging
import os
import sqlite3
import time

log = logging.getLogger("quantumos.jobs_db")

_DEFAULT_PATH = os.path.expanduser("~/.quantumos/jobs.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    status      TEXT NOT NULL,
    backend     TEXT NOT NULL,
    real_hw     INTEGER NOT NULL DEFAULT 0,
    shots       INTEGER NOT NULL,
    qubits      INTEGER NOT NULL,
    submitted   REAL NOT NULL,
    started     REAL,
    finished    REAL,
    qasm        TEXT,
    counts      TEXT,
    error       TEXT
);
"""


def _circuit_qasm(circuit):
    if circuit is None:
        return None
    try:
        from qiskit.qasm2 import dumps as qasm2_dumps
        return qasm2_dumps(circuit)
    except Exception:
        pass
    try:
        return circuit.qasm()  # very old qiskit fallback
    except Exception:
        return f"<unserializable circuit: {type(circuit).__name__}>"


class JobHistory:
    """SQLite-backed job ledger."""

    def __init__(self, path=None):
        self.path = path or _DEFAULT_PATH
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def record(self, job):
        """Record a scheduler Job (call after it finishes)."""
        result = job.result or {}
        counts = result.get("counts") or {}
        self._conn.execute(
            "INSERT OR REPLACE INTO jobs "
            "(id, name, status, backend, real_hw, shots, qubits, submitted,"
            " started, finished, qasm, counts, error)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job.job_id, job.name, str(job.status.value),
             result.get("backend", job.backend),
             1 if result.get("real_hardware") else 0,
             job.shots, job.circuit.num_qubits if job.circuit is not None else -1,
             job.submitted_at, job.started_at or None, job.finished_at or None,
             _circuit_qasm(job.circuit),
             json.dumps(counts), job.error or None),
        )
        self._conn.commit()
        log.info("recorded job #%d '%s' -> %s", job.job_id, job.name, self.path)

    def list(self, status=None, limit=50):
        q = "SELECT id, name, status, backend, real_hw, shots, qubits, submitted, finished FROM jobs"
        args = []
        if status:
            q += " WHERE status = ?"
            args.append(status)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        cols = ["id", "name", "status", "backend", "real_hw", "shots",
                "qubits", "submitted", "finished"]
        return [dict(zip(cols, row)) for row in self._conn.execute(q, args)]

    def get(self, job_id):
        row = self._conn.execute(
            "SELECT id, name, status, backend, real_hw, shots, qubits,"
            " submitted, started, finished, qasm, counts, error"
            " FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"no recorded job #{job_id}")
        cols = ["id", "name", "status", "backend", "real_hw", "shots",
                "qubits", "submitted", "started", "finished",
                "qasm", "counts", "error"]
        rec = dict(zip(cols, row))
        rec["counts"] = json.loads(rec["counts"]) if rec["counts"] else {}
        return rec

    def count(self):
        return self._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    def close(self):
        self._conn.close()


def format_record(rec):
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec["submitted"]))
    hw = "REAL QPU" if rec["real_hw"] else "simulator"
    lines = [
        f"job #{rec['id']} — {rec['name']}",
        f"  status : {rec['status']}  backend: {rec['backend']} ({hw})",
        f"  shots  : {rec['shots']}  qubits: {rec['qubits']}  submitted: {when}",
    ]
    if rec["error"]:
        lines.append(f"  error  : {rec['error']}")
    counts = rec["counts"] or {}
    if counts:
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
        lines.append("  top outcomes:")
        for k, v in top:
            lines.append(f"    {k}: {v}")
    return "\n".join(lines)
