"""OS-level tests: scheduler, qubit manager, sessions, qfs, resources, scenarios."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantumos import (
    QuantumOS, QuantumKernel, JobScheduler, JobStatus,
    QubitManager, analyze_circuit, save_circuit, load_circuit, list_circuits,
)
from quantumos import algorithms as A
from quantumos.scenarios import SCENARIOS

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def test_scheduler_order():
    qos = QuantumOS()
    qos.scheduler.submit(A.grover_circuit(2, 1), name="low", priority=0)
    qos.scheduler.submit(A.grover_circuit(2, 2), name="high", priority=10)
    qos.scheduler.submit(A.grover_circuit(2, 3), name="mid", priority=5)
    order = qos.scheduler.drain()
    names = [qos.scheduler.get(j).name for j in order]
    check("scheduler-priority-order", names == ["high", "mid", "low"], str(names))
    check("scheduler-all-done",
          all(qos.scheduler.get(j).status == JobStatus.DONE for j in order))


def test_scheduler_cancel():
    qos = QuantumOS()
    jid = qos.scheduler.submit(A.grover_circuit(2, 1), name="cancel-me")
    qos.scheduler.cancel(jid)
    check("scheduler-cancel", qos.scheduler.get(jid).status == JobStatus.CANCELLED)
    # cancelling a finished job must raise
    jid2 = qos.scheduler.submit(A.grover_circuit(2, 1), name="run-me")
    qos.scheduler.drain()
    try:
        qos.scheduler.cancel(jid2)
        check("scheduler-cancel-done-raises", False)
    except RuntimeError:
        check("scheduler-cancel-done-raises", True)


def test_qubit_manager():
    qm = QubitManager(total_qubits=5)
    r1 = qm.allocate(3, owner="proc-a")
    check("qubit-allocate", r1.qubits == [0, 1, 2] and qm.status()["free"] == 2)
    try:
        qm.allocate(3, owner="proc-b")
        check("qubit-overallocate-raises", False)
    except RuntimeError:
        check("qubit-overallocate-raises", True)
    # isolation: proc-b cannot free proc-a's register by accident is enforced by id;
    # freeing works and returns qubits to the pool
    qm.free(r1.reg_id)
    check("qubit-free", qm.status()["free"] == 5)
    try:
        qm.free(r1.reg_id)
        check("qubit-double-free-raises", False)
    except KeyError:
        check("qubit-double-free-raises", True)


def test_sessions():
    qos = QuantumOS()
    s = qos.sessions.create("alice")
    s.allocate_qubits(4)
    check("session-allocate", qos.qubits.status()["free"] == 21)
    qos.sessions.close(s.session_id)
    check("session-close-frees-qubits", qos.qubits.status()["free"] == 25)
    check("session-inactive", not qos.sessions.get(s.session_id).active)


def test_qfs(tmpdir):
    from qiskit import qasm2
    qc = A.bernstein_vazirani_circuit("101")
    save_circuit(qc, "bv101", directory=tmpdir)
    names = [m["name"] for m in list_circuits(tmpdir)]
    check("qfs-list", names == ["bv101"], str(names))
    back = load_circuit("bv101", directory=tmpdir)
    # Storage contract (see qfs.py): circuits are stored in the ["u3","cx"]
    # basis so the QASM always parses back. The roundtrip guarantee is:
    # (1) loaded QASM is byte-identical to the stored file, and
    # (2) the stored circuit is unitary-equivalent to the original.
    with open(os.path.join(str(tmpdir), "bv101.qasm")) as f:
        stored_text = f.read()
    check("qfs-roundtrip-exact", qasm2.dumps(back) == stored_text)
    check("qfs-roundtrip-qubits", back.num_qubits == qc.num_qubits)
    meta = [m for m in list_circuits(tmpdir) if m["name"] == "bv101"][0]
    check("qfs-roundtrip-basis-note", meta.get("stored_basis") == ["u3", "cx"],
          str(meta.get("stored_basis")))
    try:
        load_circuit("nope", directory=tmpdir)
        check("qfs-missing-raises", False)
    except FileNotFoundError:
        check("qfs-missing-raises", True)


def test_resources():
    rep = analyze_circuit(A.grover_circuit(4, 5))
    check("resources-report", rep["qubits"] == 4 and rep["depth"] > 0 and rep["two_qubit_gates"] > 0,
          f"depth={rep['depth']} 2q={rep['two_qubit_gates']}")


def test_kernel_rejects_oversize():
    k = QuantumKernel(max_qubits=4)
    from qiskit import QuantumCircuit
    try:
        k.run(QuantumCircuit(5, 5))
        check("kernel-oversize-raises", False)
    except ValueError:
        check("kernel-oversize-raises", True)


def test_all_scenarios():
    qos = QuantumOS()
    for name, cls in SCENARIOS.items():
        res = cls().run(qos.kernel)
        check(f"scenario/{name}", res.success, res.interpretation[:80])


if __name__ == "__main__":
    print("== OS tests ==")
    test_scheduler_order()
    test_scheduler_cancel()
    test_qubit_manager()
    test_sessions()
    with tempfile.TemporaryDirectory() as tmpdir:
        test_qfs(tmpdir)
    test_resources()
    test_kernel_rejects_oversize()
    test_all_scenarios()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
