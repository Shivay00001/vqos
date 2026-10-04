"""Real quantum hardware backend: IBM Quantum free tier via Qiskit Runtime.

The token is NEVER hardcoded and NEVER logged. It is read from (in order):
  1. the `token` argument,
  2. the QUANTUMOS_IBM_TOKEN environment variable,
  3. ~/.quantumos/ibm_token (file, created with mode 0o600).

Requires the optional `qiskit-ibm-runtime` package. Without a token the
whole OS runs on the local simulator — both code paths are identical
from the scheduler's point of view.
"""

import logging
import os

log = logging.getLogger("quantumos.hardware")

_TOKEN_FILE = os.path.expanduser("~/.quantumos/ibm_token")


class IBMQuantumBackend:
    """Thin wrapper over Qiskit Runtime Sampler."""

    def __init__(self, token=None):
        self._token = token or os.environ.get("QUANTUMOS_IBM_TOKEN")
        if not self._token and os.path.exists(_TOKEN_FILE):
            with open(_TOKEN_FILE) as f:
                self._token = f.read().strip()
        self._service = None

    @staticmethod
    def save_token(token):
        """Store a token with owner-only permissions. Call once, then forget it."""
        d = os.path.dirname(_TOKEN_FILE)
        os.makedirs(d, exist_ok=True)
        with open(_TOKEN_FILE, "w") as f:
            f.write(token.strip() + "\n")
        os.chmod(_TOKEN_FILE, 0o600)
        log.info("IBM token saved to %s (mode 600)", _TOKEN_FILE)

    def is_configured(self):
        return bool(self._token)

    def _service_or_raise(self):
        if not self._token:
            raise RuntimeError(
                "No IBM Quantum token. Get a free one at quantum.ibm.com, then run: "
                "qos hardware save-token <TOKEN>  (or set QUANTUMOS_IBM_TOKEN)."
            )
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError as exc:
            raise RuntimeError(
                "qiskit-ibm-runtime is not installed. Install it with: "
                "pip install qiskit-ibm-runtime"
            ) from exc
        if self._service is None:
            # NOTE: token value is never printed or logged anywhere in this file.
            self._service = QiskitRuntimeService(channel="ibm_quantum", token=self._token)
        return self._service

    def backends(self):
        """List available real QPUs (names, qubits, operational)."""
        service = self._service_or_raise()
        return [
            {"name": b.name, "qubits": b.num_qubits, "operational": b.status().operational}
            for b in service.backends()
        ]

    def submit(self, circuit, shots=1024, backend_name=None):
        """Submit a circuit to a real QPU. Returns a result dict like the kernel."""
        from qiskit_ibm_runtime import SamplerV2 as Sampler

        service = self._service_or_raise()
        backend = service.backend(backend_name) if backend_name else service.least_busy(
            operational=True, simulator=False
        )
        log.info("submitting to real QPU %s (%d shots) — queue wait expected", backend.name, shots)
        sampler = Sampler(mode=backend)
        job = sampler.run([circuit], shots=shots)
        result = job.result()
        counts = result[0].data.meas.get_counts() if hasattr(result[0].data, "meas") else {}
        log.info("QPU job %s done on %s", job.job_id, backend.name)
        return {
            "ok": True,
            "counts": {k: int(v) for k, v in counts.items()},
            "shots": shots,
            "qubits": circuit.num_qubits,
            "backend": backend.name,
            "job_id": job.job_id,
            "real_hardware": True,
        }
