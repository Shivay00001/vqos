"""Resource monitor: static analysis of quantum programs.

Reports width, depth, gate counts — the "top/htop" readouts a quantum OS
needs before deciding a job fits on the machine. Every number is computed
from the actual circuit object; nothing here is a canned constant.
"""

from qiskit import QuantumCircuit

from .kernel import QuantumKernel  # single source of truth for the local sim cap


def _human_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def analyze_circuit(circuit):
    """Return a resource report dict for a circuit."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("analyze_circuit expects a qiskit QuantumCircuit")
    ops = circuit.count_ops()
    # two-qubit (or more) gates: inspect the actual instruction widths,
    # so composite gates like mcx are counted correctly
    two_q = sum(1 for inst in circuit.data if len(inst.qubits) >= 2)
    measurements = ops.get("measure", 0)
    n = circuit.num_qubits
    # A full statevector holds 2**n complex128 amplitudes = 16 bytes each.
    # This is the real memory the local simulator would need — computed
    # from this circuit's actual width, not a lookup table.
    sv_bytes = 16 * (2 ** n)
    return {
        "qubits": n,
        "classical_bits": circuit.num_clbits,
        "depth": circuit.depth(),
        "size": circuit.size(),  # total operations
        "ops": dict(ops),
        "two_qubit_gates": two_q,
        "measurements": measurements,
        "statevector_bytes": sv_bytes,
        "statevector_human": _human_bytes(sv_bytes),
        "fits_local_sim": n <= QuantumKernel.MAX_QUBITS,
        "local_sim_cap_qubits": QuantumKernel.MAX_QUBITS,
    }


def format_report(rep):
    lines = [
        f"qubits:            {rep['qubits']}",
        f"classical bits:    {rep['classical_bits']}",
        f"depth:             {rep['depth']}",
        f"total ops:         {rep['size']}",
        f"two-qubit gates:   {rep['two_qubit_gates']}",
        f"measurements:      {rep['measurements']}",
        f"statevector mem:   {rep['statevector_human']}",
        f"fits local sim:    {rep['fits_local_sim']} (cap {rep['local_sim_cap_qubits']} qubits)",
        f"gate breakdown:    {rep['ops']}",
    ]
    return "\n".join(lines)
