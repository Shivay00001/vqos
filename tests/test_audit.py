"""Audit regression tests — behavioral proofs, not text searches.

Covers: scheduler priority queue-jumping, session isolation, exact QASM
roundtrip, backend provenance on every result, real resource measurements,
web-UI route health + 400s on bad input, hardware honesty (no token -> no
fake QPU), and the qfs basis-transpile storage guarantee.
"""

import os
import sys

import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantumos import (
    QuantumOS, QuantumKernel, QubitManager, SessionManager,
    save_circuit, load_circuit, list_circuits, analyze_circuit,
)
from quantumos import algorithms as A
from quantumos.hardware import IBMQuantumBackend
from quantumos.kernel import QuantumKernel as K2
from quantumos.server import create_app


# --------------------------------------------------------------------------
# scheduler: a high-priority job really jumps the queue
# --------------------------------------------------------------------------
def test_priority_jumps_queue():
    qos = QuantumOS()
    lows = [qos.scheduler.submit(A.grover_circuit(2, 1), name=f"low-{i}", priority=0)
            for i in range(3)]
    high = qos.scheduler.submit(A.grover_circuit(2, 1), name="urgent", priority=50)
    first = qos.scheduler.process_next()  # single step, highest priority first
    assert first == high, f"expected urgent job #{high} to run first, got #{first}"
    job = qos.scheduler.get(high)
    assert job.status.value == "DONE" and job.result["ok"]
    # the low-priority jobs are still queued, untouched
    assert all(qos.scheduler.get(j).status.value == "QUEUED" for j in lows)


# --------------------------------------------------------------------------
# sessions: allocation-level isolation between sessions
# --------------------------------------------------------------------------
def test_session_isolation():
    qm = QubitManager(total_qubits=10)
    sm = SessionManager(qm)
    a = sm.create("alice")
    b = sm.create("bob")
    ra = a.allocate_qubits(4)
    rb = b.allocate_qubits(4)
    # physical qubit sets are disjoint: A's state is invisible to B
    assert set(ra.qubits).isdisjoint(set(rb.qubits)), (ra.qubits, rb.qubits)
    # owners are tracked per register
    owners = {r["owner"] for r in qm.status()["registers"]}
    assert owners == {"session:1", "session:2"}, owners
    # closing A frees only A's qubits; B keeps working
    sm.close(a.session_id)
    assert qm.status()["free"] == 6
    assert rb.reg_id in qm._allocated
    # a closed session cannot allocate
    with pytest.raises(RuntimeError):
        a.allocate_qubits(1)
    # B cannot grab A's freed qubits beyond what is actually free
    with pytest.raises(RuntimeError):
        b.allocate_qubits(7)  # only 6 free


# --------------------------------------------------------------------------
# qfs: save -> load is byte-exact on the stored QASM, for every gate family
# --------------------------------------------------------------------------
@pytest.mark.parametrize("builder", [
    lambda: A.grover_circuit(4, 5),            # mcx composite gates
    lambda: A.bernstein_vazirani_circuit("101"),
    lambda: A.deutsch_jozsa_circuit(3, "balanced"),
    lambda: A.teleportation_circuit("one"),
    lambda: A.superdense_circuit("10"),
    lambda: A.shor_15_circuit(),               # swaps + inverse QFT
    lambda: A.qft_circuit(3),                  # cp rotations
])
def test_qfs_exact_roundtrip(tmp_path, builder):
    qc = builder()
    d = str(tmp_path)
    save_circuit(qc, "c", directory=d)
    with open(os.path.join(d, "c.qasm")) as f:
        stored_text = f.read()
    back = load_circuit("c", directory=d)
    assert qasm2.dumps(back) == stored_text, "loaded circuit QASM != stored QASM"
    # unitary equivalence with the original (stored in u3/cx basis).
    # Measurements carry no unitary content, so compare the unitary part.
    from qiskit.quantum_info import Operator
    def _unitary(c):
        c2 = c.remove_final_measurements(inplace=False) or c
        return Operator(c2)
    assert _unitary(back).equiv(_unitary(qc)), "stored circuit is not unitary-equivalent"
    # metadata is honest about the basis spelling
    meta = list_circuits(d)[0]
    assert meta["stored_basis"] == ["u3", "cx"]
    assert meta["qubits"] == qc.num_qubits


# --------------------------------------------------------------------------
# backend provenance: every result says where it ran
# --------------------------------------------------------------------------
def test_kernel_result_provenance_success():
    res = QuantumKernel().run(A.grover_circuit(2, 1), shots=16)
    assert res["ok"]
    assert res["backend"] == "simulator"
    assert res["real_hardware"] is False


def test_kernel_measurement_free_circuit():
    # A circuit with no measurements simulates fine; the kernel must NOT
    # crash and must NOT invent counts — it returns empty counts + a note.
    res = QuantumKernel().run(A.qft_circuit(3), shots=16)
    assert res["ok"], res.get("error")
    assert res["counts"] == {}
    assert "no measurements" in res.get("note", "")
    assert res["backend"] == "simulator"


def test_kernel_result_provenance_failure():
    qc = QuantumCircuit(1, 1)
    qc.rx(Parameter("t"), 0)  # unbound parameter -> Aer raises -> failure dict
    qc.measure(0, 0)
    res = QuantumKernel().run(qc, shots=8)
    assert not res["ok"] and res["error"]
    assert res["backend"] == "simulator"
    assert res["real_hardware"] is False


def test_scheduler_result_provenance():
    qos = QuantumOS()
    jid = qos.scheduler.submit(A.grover_circuit(2, 1), name="prov", shots=16)
    qos.scheduler.drain()
    res = qos.scheduler.get(jid).result
    assert res["ok"] and res["backend"] == "simulator" and res["real_hardware"] is False


def test_ibm_submit_fails_fast_without_token(monkeypatch):
    monkeypatch.delenv("QUANTUMOS_IBM_TOKEN", raising=False)
    qos = QuantumOS()
    assert not qos.hardware.is_configured()
    with pytest.raises(RuntimeError, match="no IBM Quantum token"):
        qos.scheduler.submit(A.grover_circuit(2, 1), name="qpu-job", backend="ibm")
    # nothing was queued for a job that could never run
    assert qos.scheduler.list() == []


def test_ibm_submit_queues_when_configured(monkeypatch):
    qos = QuantumOS()
    monkeypatch.setattr(qos.hardware, "is_configured", lambda: True)
    jid = qos.scheduler.submit(A.grover_circuit(2, 1), name="qpu-job", backend="ibm", shots=16)
    assert qos.scheduler.get(jid).status.value == "QUEUED"


# --------------------------------------------------------------------------
# resources: real measurements from the circuit object
# --------------------------------------------------------------------------
def test_resources_real_measurements():
    rep = analyze_circuit(A.grover_circuit(4, 5))
    # 4 qubits -> 2**4 complex128 amplitudes x 16 bytes = 256 B, from the object
    assert rep["statevector_bytes"] == 16 * 2 ** 4 == 256
    assert "B" in rep["statevector_human"]
    # cap is derived from the kernel, not a magic constant in resources.py
    assert rep["local_sim_cap_qubits"] == K2.MAX_QUBITS
    big = QuantumCircuit(K2.MAX_QUBITS + 1)
    assert analyze_circuit(big)["fits_local_sim"] is False
    ok_qc = QuantumCircuit(K2.MAX_QUBITS)
    assert analyze_circuit(ok_qc)["fits_local_sim"] is True


# --------------------------------------------------------------------------
# hardware token storage: mode 600, never the real path in tests
# --------------------------------------------------------------------------
def test_save_token_mode_600(tmp_path, monkeypatch):
    fake = str(tmp_path / "ibm_token")
    monkeypatch.setattr("quantumos.hardware._TOKEN_FILE", fake)
    monkeypatch.delenv("QUANTUMOS_IBM_TOKEN", raising=False)
    IBMQuantumBackend.save_token("  secret-token  ")
    assert os.path.exists(fake)
    assert oct(os.stat(fake).st_mode & 0o777) == "0o600"
    with open(fake) as f:
        assert f.read().strip() == "secret-token"
    assert IBMQuantumBackend().is_configured()


# --------------------------------------------------------------------------
# web UI: every route, real content, 400s on bad input
# --------------------------------------------------------------------------
@pytest.fixture()
def client():
    return create_app(QuantumOS()).test_client()


def test_web_index(client):
    r = client.get("/")
    assert r.status_code == 200 and b"QuantumOS" in r.data and b"qubits free" in r.data


def test_web_submit_form(client):
    r = client.get("/submit")
    assert r.status_code == 200 and b"grover" in r.data


def test_web_submit_valid_runs_job(client):
    r = client.post("/submit", data={"algo": "grover", "shots": "64", "priority": "0"})
    assert r.status_code == 302, r.status_code  # redirect to the finished job
    r2 = client.get("/jobs/1")
    assert r2.status_code == 200 and b"DONE" in r2.data and b"simulator" in r2.data


def test_web_submit_bad_input_400(client):
    assert client.post("/submit", data={"algo": "grover", "shots": "abc"}).status_code == 400
    assert client.post("/submit", data={"algo": "grover", "shots": "0"}).status_code == 400
    assert client.post("/submit", data={"algo": "grover", "shots": "-5"}).status_code == 400
    assert client.post("/submit", data={"algo": "grover", "priority": "xyz"}).status_code == 400
    assert client.post("/submit", data={"algo": "nope", "shots": "64"}).status_code == 400


def test_web_job_404(client):
    assert client.get("/jobs/99999").status_code == 404


def test_web_scenarios(client):
    r = client.get("/scenarios")
    assert r.status_code == 200 and b"warehouse-search" in r.data


def test_web_api_status(client):
    r = client.get("/api/status")
    assert r.status_code == 200 and r.get_json()["qubits"]["total"] == 25


def test_web_crypto_routes(client):
    assert client.get("/crypto").status_code == 200
    r = client.get("/crypto/hash")
    assert r.status_code == 200 and b"AES-256" in r.data
    r = client.get("/crypto/shor?n=15")
    assert r.status_code == 200 and b"3, 5" in r.data
    r = client.get("/crypto/pin?pin=1234")
    assert r.status_code == 200 and b"found 1234" in r.data


def test_web_crypto_bad_input_400(client):
    assert client.get("/crypto/shor?n=abc").status_code == 400
    assert client.get("/crypto/shor?n=17").status_code == 400   # not a toy N
    assert client.get("/crypto/pin?pin=xyz").status_code == 400
    assert client.get("/crypto/pin?pin=10000").status_code == 400
    assert client.get("/crypto/pin?pin=-1").status_code == 400
