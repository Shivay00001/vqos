"""Quantum filesystem (qfs): persistent storage for quantum programs.

Circuits are saved as OpenQASM 2.0 text + a JSON sidecar with metadata.
Load reconstructs an identical circuit.
"""

import json
import logging
import os
import time

from qiskit import QuantumCircuit, qasm2

log = logging.getLogger("quantumos.qfs")


def _paths(directory, name):
    base = os.path.join(directory, name)
    return base + ".qasm", base + ".json"


def save_circuit(circuit, name, directory="qfs"):
    """Save a circuit. Returns the .qasm path."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("save_circuit expects a qiskit QuantumCircuit")
    os.makedirs(directory, exist_ok=True)
    qasm_path, json_path = _paths(directory, name)
    with open(qasm_path, "w") as f:
        f.write(qasm2.dumps(circuit))
    meta = {
        "name": name,
        "qubits": circuit.num_qubits,
        "clbits": circuit.num_clbits,
        "depth": circuit.depth(),
        "ops": dict(circuit.count_ops()),
        "saved_at": time.time(),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("saved circuit '%s' -> %s", name, qasm_path)
    return qasm_path


def load_circuit(name, directory="qfs"):
    """Load a circuit previously saved with save_circuit."""
    qasm_path, _ = _paths(directory, name)
    if not os.path.exists(qasm_path):
        raise FileNotFoundError(f"no saved circuit '{name}' in {directory}")
    with open(qasm_path) as f:
        circuit = qasm2.loads(f.read())
    log.info("loaded circuit '%s' (%d qubits)", name, circuit.num_qubits)
    return circuit


def list_circuits(directory="qfs"):
    """List saved circuits with their metadata."""
    out = []
    if not os.path.isdir(directory):
        return out
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".json"):
            with open(os.path.join(directory, fname)) as f:
                out.append(json.load(f))
    return out


def delete_circuit(name, directory="qfs"):
    qasm_path, json_path = _paths(directory, name)
    for p in (qasm_path, json_path):
        if os.path.exists(p):
            os.remove(p)
    log.info("deleted circuit '%s'", name)
