"""Quantum kernel: the execution engine of QuantumOS.

Wraps Qiskit's Aer simulator (statevector / qasm). This is the layer that
actually "runs" quantum programs on this machine. Real-hardware execution
lives in hardware.py; the scheduler treats both uniformly.
"""

import logging
import time

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

log = logging.getLogger("quantumos.kernel")


def depolarizing_noise_model(p1=0.001, p2=0.01):
    """Build a simple depolarizing noise model (single + two-qubit gates)."""
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "y", "z"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx", "cz", "swap"])
    return noise


class QuantumKernel:
    """Local quantum execution kernel backed by Qiskit Aer."""

    # Realistic guidance: statevector memory doubles per qubit.
    # 20 qubits ~= 16 MB statevector, 25 qubits ~= 512 MB. We cap at 25.
    MAX_QUBITS = 25

    def __init__(self, default_shots=1024, seed=42, max_qubits=MAX_QUBITS):
        self.default_shots = default_shots
        self.seed = seed
        self.max_qubits = max_qubits
        self._sim = AerSimulator()
        log.info("QuantumKernel ready (AerSimulator, seed=%s, max_qubits=%s)", seed, max_qubits)

    def _check(self, circuit):
        if not isinstance(circuit, QuantumCircuit):
            raise TypeError("kernel.run expects a qiskit QuantumCircuit")
        n = circuit.num_qubits
        if n > self.max_qubits:
            raise ValueError(
                f"circuit needs {n} qubits but kernel max is {self.max_qubits}. "
                "Reduce circuit size or use real quantum hardware (see hardware.py)."
            )
        if n == 0:
            raise ValueError("circuit has 0 qubits")

    def run(self, circuit, shots=None, noise_model=None, seed=None):
        """Run a circuit, return a result dict with counts + metadata."""
        self._check(circuit)
        shots = shots or self.default_shots
        seed = self.seed if seed is None else seed
        t0 = time.time()
        try:
            job = self._sim.run(
                circuit,
                shots=shots,
                noise_model=noise_model,
                seed_simulator=seed,
            )
            result = job.result()
            if circuit.num_clbits:
                counts = result.get_counts()
                note = ""
            else:
                # The simulation succeeded; there is simply nothing to count.
                # Never invent counts for a measurement-free circuit.
                counts = {}
                note = ("circuit has no measurements — no counts produced; "
                        "use kernel.statevector() for the final state")
        except Exception as exc:  # never let a bad circuit kill the OS
            log.exception("kernel run failed")
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "counts": {},
                "shots": shots,
                "qubits": circuit.num_qubits,
                "backend": "simulator",   # provenance: never claim this came from a QPU
                "real_hardware": False,
            }
        dt = time.time() - t0
        log.info("ran %d-qubit circuit: %d shots in %.2fs", circuit.num_qubits, shots, dt)
        out = {
            "ok": True,
            "counts": dict(counts),
            "shots": shots,
            "qubits": circuit.num_qubits,
            "sim_time_s": round(dt, 3),
            "noisy": noise_model is not None,
            "backend": "simulator",   # provenance: never claim this came from a QPU
            "real_hardware": False,
        }
        if note:
            out["note"] = note
        return out

    def statevector(self, circuit):
        """Return the exact statevector (for fidelity checks, small circuits)."""
        from qiskit.quantum_info import Statevector

        self._check(circuit)
        c = circuit.remove_final_measurements(inplace=False)
        if c is None:  # older qiskit returns None when inplace=False unsupported
            c = circuit.copy()
            c.remove_final_measurements()
        return Statevector(c)
