"""QuantumOS: the whole operating system in one facade."""

import logging

from .kernel import QuantumKernel
from .scheduler import JobScheduler
from .qubits import QubitManager
from .sessions import SessionManager
from .hardware import IBMQuantumBackend
from .annealing import DWaveAnnealingBackend
from .jobs_db import JobHistory
from . import noise as noise_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("quantumos")


class QuantumOS:
    """Boot the OS: kernel + scheduler + qubit manager + sessions + hardware."""

    def __init__(self, max_qubits=25, default_shots=1024, seed=42, ibm_token=None,
                 history_path=None):
        self.kernel = QuantumKernel(default_shots=default_shots, seed=seed, max_qubits=max_qubits)
        self.qubits = QubitManager(total_qubits=max_qubits)
        self.sessions = SessionManager(self.qubits)
        self.hardware = IBMQuantumBackend(token=ibm_token)
        self.annealing = DWaveAnnealingBackend()
        self.noise = noise_models
        self.history = JobHistory(path=history_path) if history_path else JobHistory()
        self.scheduler = JobScheduler(self.kernel, hardware=self.hardware,
                                      history=self.history)
        log.info(
            "QuantumOS booted: %d qubits, simulator ready, IBM hw %s, D-Wave %s",
            max_qubits,
            "configured" if self.hardware.is_configured() else "not configured (simulator only)",
            "configured" if self.annealing.is_configured() else "not configured",
        )

    def status(self):
        return {
            "qubits": self.qubits.status(),
            "sessions": [
                {"id": s.session_id, "name": s.name, "active": s.active,
                 "registers": len(s.registers), "jobs": len(s.job_ids)}
                for s in self.sessions.list(active_only=False)
            ],
            "jobs": {
                st: len(self.scheduler.list(status=st))
                for st in ("QUEUED", "RUNNING", "DONE", "FAILED", "CANCELLED")
            },
            "ibm_configured": self.hardware.is_configured(),
            "dwave_configured": self.annealing.is_configured(),
            "jobs_recorded": self.history.count(),
        }
