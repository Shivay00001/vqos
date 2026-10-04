"""Resource monitor: static analysis of quantum programs.

Reports width, depth, gate counts — the "top/htop" readouts a quantum OS
needs before deciding a job fits on the machine.
"""

from qiskit import QuantumCircuit


def analyze_circuit(circuit):
    """Return a resource report dict for a circuit."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("analyze_circuit expects a qiskit QuantumCircuit")
    ops = circuit.count_ops()
    # two-qubit (or more) gates: inspect the actual instruction widths,
    # so composite gates like mcx are counted correctly
    two_q = sum(1 for inst in circuit.data if len(inst.qubits) >= 2)
    measurements = ops.get("measure", 0)
    return {
        "qubits": circuit.num_qubits,
        "classical_bits": circuit.num_clbits,
        "depth": circuit.depth(),
        "size": circuit.size(),  # total operations
        "ops": dict(ops),
        "two_qubit_gates": two_q,
        "measurements": measurements,
        "fits_local_sim": circuit.num_qubits <= 25,
    }


def format_report(rep):
    lines = [
        f"qubits:            {rep['qubits']}",
        f"classical bits:    {rep['classical_bits']}",
        f"depth:             {rep['depth']}",
        f"total ops:         {rep['size']}",
        f"two-qubit gates:   {rep['two_qubit_gates']}",
        f"measurements:      {rep['measurements']}",
        f"fits local sim:    {rep['fits_local_sim']}",
        f"gate breakdown:    {rep['ops']}",
    ]
    return "\n".join(lines)
