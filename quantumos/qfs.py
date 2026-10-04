"""Quantum filesystem (qfs): persistent storage for quantum programs.

Circuits are saved as OpenQASM 2.0 text + a JSON sidecar with metadata.
Load reconstructs the stored circuit exactly (byte-identical QASM).

Honest storage note: on save, the circuit is transpiled to the ["u3", "cx"]
basis. This is required because qiskit's QASM 2.0 emitter cannot write some
composite gates (e.g. mcx) in parseable form — the emitted text would not
load back at all. The stored circuit is unitary-equivalent to the input
(same computation, standard-gate spelling). Metadata records both the
original and the stored gate counts so nothing is hidden.
"""

import json
import logging
import os
import time

from qiskit import QuantumCircuit, qasm2, transpile

log = logging.getLogger("quantumos.qfs")

# Basis whose every gate is defined by qelib1.inc, so qasm2 output always
# parses back. ("u" is NOT in qelib1.inc — qiskit emits it but cannot parse it.)
STORED_BASIS = ["u3", "cx"]


def _to_storable(circuit):
    """Transpile to STORED_BASIS. Unitary-equivalent to the input."""
    return transpile(circuit, basis_gates=STORED_BASIS, optimization_level=1)


def _paths(directory, name):
    base = os.path.join(directory, name)
    return base + ".qasm", base + ".json"


def save_circuit(circuit, name, directory="qfs"):
    """Save a circuit (transpiled to ["u3","cx"] for exact QASM roundtrip).

    Returns the .qasm path.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("save_circuit expects a qiskit QuantumCircuit")
    os.makedirs(directory, exist_ok=True)
    stored = _to_storable(circuit)
    qasm_path, json_path = _paths(directory, name)
    qasm_text = qasm2.dumps(stored)
    # fail loudly at save time if the text ever stops round-tripping
    assert qasm2.dumps(qasm2.loads(qasm_text)) == qasm_text, \
        "QASM roundtrip broken — refusing to store a unloadable circuit"
    with open(qasm_path, "w") as f:
        f.write(qasm_text)
    meta = {
        "name": name,
        "qubits": stored.num_qubits,
        "clbits": stored.num_clbits,
        "depth": stored.depth(),
        "ops": dict(stored.count_ops()),
        "stored_basis": STORED_BASIS,
        "original_ops": dict(circuit.count_ops()),
        "saved_at": time.time(),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("saved circuit '%s' -> %s (basis %s)", name, qasm_path, STORED_BASIS)
    return qasm_path


def load_circuit(name, directory="qfs"):
    """Load a circuit previously saved with save_circuit.

    Returns the stored circuit exactly — qasm2.dumps of the result is
    byte-identical to the saved .qasm file. Note the stored form is the
    ["u3", "cx"] basis spelling (see save_circuit); it is
    unitary-equivalent to the circuit that was passed to save_circuit.
    """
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
