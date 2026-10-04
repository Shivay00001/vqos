"""Realistic noise models and device profiles for QuantumOS.

Goes beyond the toy depolarizing model in kernel.py: T1/T2 thermal
relaxation (like a real superconducting device), readout errors, and a
5-qubit device profile (fake-backend style) with a coupling map that the
transpiler can target. Also provides the density-matrix simulation path,
which is the correct way to simulate noisy circuits.
"""

import logging

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)

log = logging.getLogger("quantumos.noise")


# --------------------------------------------------------------------------
# device profile (fake-backend style, modeled on a 5-qubit line device)
# --------------------------------------------------------------------------
def device_profile_5q():
    """A realistic 5-qubit device profile: coupling map, per-qubit T1/T2,
    gate durations, gate errors and readout errors.

    Values are representative of early superconducting hardware (not a
    claim about any specific real device).
    """
    return {
        "name": "vqos-5q-line (simulated device profile)",
        "n_qubits": 5,
        # linear coupling 0-1-2-3-4
        "coupling_map": [[0, 1], [1, 2], [2, 3], [3, 4]],
        "t1_us": [120.0, 100.0, 140.0, 110.0, 95.0],
        "t2_us": [80.0, 90.0, 100.0, 70.0, 85.0],
        "gate_time_1q_ns": 35.0,
        "gate_time_2q_ns": 400.0,
        "readout_time_ns": 3000.0,
        "readout_error": [0.020, 0.025, 0.018, 0.030, 0.022],
        "depol_1q": 0.0008,
        "depol_2q": 0.008,
    }


# --------------------------------------------------------------------------
# noise model builders
# --------------------------------------------------------------------------
def thermal_noise_model(t1_s, t2_s, gate_time_s, depol_p=0.0, excited_pop=0.0):
    """Thermal-relaxation error, optionally followed by depolarizing noise.

    Composition order (physical): the gate takes gate_time_s (thermal
    relaxation during it), then a depolarizing channel is applied.
    """
    err = thermal_relaxation_error(t1_s, t2_s, gate_time_s, excited_pop)
    if depol_p > 0:
        err = err.compose(depolarizing_error(depol_p, err.num_qubits))
    return err


def noise_model_from_profile(profile=None):
    """Build a full NoiseModel from a device profile.

    Per qubit: thermal relaxation during 1q gates composed with 1q
    depolarizing. Per coupling edge: per-qubit thermal relaxation during
    the 2q gate time (tensored) composed with 2q depolarizing. Per qubit:
    readout error. This mirrors how qiskit fake backends are constructed.
    """
    profile = profile or device_profile_5q()
    nq = profile["n_qubits"]
    t1 = [x * 1e-6 for x in profile["t1_us"]]
    t2 = [x * 1e-6 for x in profile["t2_us"]]
    t_1q = profile["gate_time_1q_ns"] * 1e-9
    t_2q = profile["gate_time_2q_ns"] * 1e-9
    dep1 = profile.get("depol_1q", 0.0)
    dep2 = profile.get("depol_2q", 0.0)
    noise = NoiseModel()

    one_q_gates = ["u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "y", "z", "s", "t", "id"]
    two_q_gates = ["cx", "cz", "swap", "rzz"]
    for q in range(nq):
        err = thermal_relaxation_error(t1[q], t2[q], t_1q)
        if dep1:
            err = err.compose(depolarizing_error(dep1, 1))
        noise.add_quantum_error(err, one_q_gates, [q])
    for a, b in profile["coupling_map"]:
        err = thermal_relaxation_error(t1[a], t2[a], t_2q).expand(
            thermal_relaxation_error(t1[b], t2[b], t_2q))
        if dep2:
            err = err.compose(depolarizing_error(dep2, 2))
        noise.add_quantum_error(err, two_q_gates, (a, b))
    for q in range(nq):
        r = profile["readout_error"][q]
        noise.add_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]), [q])
    log.info("built noise model from profile '%s'", profile["name"])
    return noise


def readout_only_model(p0=0.02, p1=0.03, n_qubits=1):
    """Pure readout-error model (for calibration / mitigation demos)."""
    noise = NoiseModel()
    for q in range(n_qubits):
        noise.add_readout_error(ReadoutError([[1 - p0, p1], [p0, 1 - p1]]), [q])
    return noise


# --------------------------------------------------------------------------
# density-matrix simulation (the correct noisy-simulation path)
# --------------------------------------------------------------------------
def run_density(circuit, noise_model=None, shots=1024, seed=42):
    """Run a circuit with the density-matrix simulator.

    This is the physically correct way to simulate noisy circuits
    (statevector + noise is an approximation). Returns a kernel-style
    result dict with backend provenance.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("run_density expects a qiskit QuantumCircuit")
    sim = AerSimulator(method="density_matrix")
    job = sim.run(circuit, shots=shots, noise_model=noise_model,
                  seed_simulator=seed)
    result = job.result()
    counts = result.get_counts() if circuit.num_clbits else {}
    return {
        "ok": True,
        "counts": dict(counts),
        "shots": shots,
        "qubits": circuit.num_qubits,
        "backend": "simulator",
        "real_hardware": False,
        "method": "density_matrix",
        "noisy": noise_model is not None,
    }
