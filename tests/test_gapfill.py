"""Gap-fill tests: every new algorithm/system/feature verified against
known analytical results. No mocks — all tests execute real circuits."""

import math
import os

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantumos import advanced_algorithms as AA
from quantumos import noise as NZ
from quantumos import transpile as TP
from quantumos import mitigation as MT
from quantumos import benchmarks as BM
from quantumos import annealing as AN
from quantumos import viz as VZ
from quantumos.runtime import VariationalSession
from quantumos.jobs_db import JobHistory
from quantumos import QuantumOS


def _same_up_to_phase(A, B, tol=1e-8):
    """True if unitaries A, B differ only by global phase."""
    A = np.asarray(A, dtype=complex)
    B = np.asarray(B, dtype=complex)
    if A.shape != B.shape:
        return False
    # find a nonzero element of B to fix the phase
    idx = np.unravel_index(int(np.argmax(np.abs(B))), B.shape)
    if abs(B[idx]) < 1e-12:
        return np.allclose(A, B, atol=tol)
    phase = A[idx] / B[idx]
    return np.allclose(A, phase * B, atol=tol)


# ======================================================================
# advanced algorithms
# ======================================================================
def test_simon_finds_hidden():
    for s in ("101", "1101", "0110"):
        r = AA.simon_run(s, shots=500, seed=7)
        assert r["success"], f"Simon failed for s={s}, got {r['found']}"


def test_simon_rejects_zero_string():
    with pytest.raises(ValueError):
        AA.simon_circuit("000")


def test_qpe_t_gate_exact():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import TGate
    prep = QuantumCircuit(1)
    prep.x(0)
    qc = AA.qpe_circuit(TGate().to_matrix(), 3, prep)
    counts = AA.sample_counts_statevector(qc, 400, seed=7)
    phase, s, key = AA.qpe_estimate_phase(counts, 3)
    assert key == "100"           # qubit0=MSB convention -> s=1 displays '100'
    assert abs(phase - 0.125) < 1e-9


def test_quantum_counting_finds_one():
    r = AA.quantum_counting_run(3, 5, t=6, shots=600, seed=7)
    assert r["estimated_M"] == 1, r


def test_amplitude_estimation():
    th = math.pi / 6
    Amat = np.array([[math.cos(th), -math.sin(th)],
                     [math.sin(th), math.cos(th)]])
    r = AA.amplitude_estimation_run(Amat, t=6, shots=600, seed=7)
    assert abs(r["true_a"] - 0.25) < 1e-12
    assert r["abs_error"] < 0.05, r


def test_repetition_code_beats_physical():
    r = AA.repetition_code_logical_error(0.1)
    assert abs(r["logical_error_rate"] - (3 * 0.01 * 0.9 + 0.001)) < 1e-12
    assert r["helps"] is True
    assert r["improvement_factor"] > 3.0


def test_hhl_2x2():
    r = AA.hhl_2x2_run()
    assert r["success"] is True
    assert r["fidelity"] > 0.999
    assert r["success_probability"] > 0.5
    assert abs(r["solution"][0] - 0.9486832980505138) < 1e-6


def test_quantum_walk_ballistic():
    r = AA.quantum_walk_run(16, 10)
    assert r["ballistic"] is True
    assert r["quantum_variance"] > 1.5 * r["classical_variance"]
    assert abs(sum(r["quantum_distribution"]) - 1.0) < 1e-9


# ======================================================================
# noise & realism
# ======================================================================
def test_device_profile_shape():
    p = NZ.device_profile_5q()
    assert p["n_qubits"] == 5
    assert len(p["coupling_map"]) == 4
    assert len(p["t1_us"]) == 5 and len(p["readout_error"]) == 5


def test_realistic_noise_degrades_bell():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    nm = NZ.noise_model_from_profile()
    noisy = NZ.run_density(qc, noise_model=nm, shots=3000, seed=1)
    ideal = NZ.run_density(qc, shots=3000, seed=1)
    def good(c):
        t = sum(c.values())
        return (c.get("00", 0) + c.get("11", 0)) / t
    assert good(ideal["counts"]) > 0.99
    assert good(noisy["counts"]) < good(ideal["counts"])
    assert noisy["method"] == "density_matrix"
    assert noisy["backend"] == "simulator" and noisy["real_hardware"] is False


# ======================================================================
# transpiler
# ======================================================================
def test_to_basis():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rzz(0.7, 0, 1)
    out = TP.to_basis(qc, basis=("u", "cx"))
    ops = set(out.count_ops()) - {"barrier", "measure"}
    assert ops <= {"u", "cx"}, ops


def test_cancel_inverses():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(0)      # cancels
    qc.x(1)
    qc.z(0)      # must NOT cancel with anything (separates the CX pair)
    qc.cx(0, 1)
    qc.cx(0, 1)  # cancels
    out, removed = TP.cancel_inverses(qc)
    assert removed == 4
    # unitary equivalence up to global phase (add measurements-free compare)
    assert _same_up_to_phase(Operator(qc).data, Operator(out).data)
    assert out.count_ops().get("h", 0) == 0


def test_cancel_inverses_no_false_positive():
    # H(0), X(0), H(0): the H pair is NOT adjacent on qubit 0 -> no cancel
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    out, removed = TP.cancel_inverses(qc)
    assert removed == 0
    assert out.depth() == 3


def test_merge_1q():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.h(0)
    out, fused = TP.merge_1q(qc)
    assert fused == 2
    assert _same_up_to_phase(Operator(qc).data, Operator(out).data)
    assert sum(out.count_ops().values()) == 1


def test_layout_and_route():
    coupling = [[0, 1], [1, 2]]  # line; (0,2) not directly connected
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)  # needs routing
    qc.cx(1, 2)
    routed, info = TP.layout_and_route(qc, coupling)
    assert info["swaps_inserted"] > 0
    # every 2q gate now on a connected pair
    for inst in routed.data:
        qs = [routed.find_bit(q).index for q in inst.qubits]
        if len(qs) == 2 and inst.operation.name not in ("barrier", "swap"):
            assert (qs[0], qs[1]) in [(0, 1), (1, 0), (1, 2), (2, 1)], qs
    # statevector equivalence up to the final qubit permutation (exact)
    v2p = info["final_layout_v2p"]
    sv_orig = Statevector(qc).data
    sv_rout = Statevector(routed).data
    n = qc.num_qubits
    unpermuted = np.zeros_like(sv_rout)
    for j in range(len(sv_rout)):
        i = 0
        for v, p in enumerate(v2p):
            if (j >> p) & 1:
                i |= (1 << v)
        unpermuted[i] = sv_rout[j]
    assert _same_up_to_phase(sv_orig, unpermuted, tol=1e-8)


def test_transpile_report():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(0)
    qc.cx(0, 1)
    rep = TP.transpile_report(qc, coupling_map=[[0, 1]])
    assert set(rep["stages"]) == {"input", "basis_decomposed",
                                  "inverse_cancelled", "merged_1q", "routed"}
    assert rep["stages"]["input"]["depth"] >= rep["stages"]["inverse_cancelled"]["depth"]
    assert "depth" in rep["stages"]["routed"]


# ======================================================================
# mitigation
# ======================================================================
def test_readout_mitigation_recovers():
    from qiskit_aer import AerSimulator
    nm = NZ.readout_only_model(p0=0.05, p1=0.05, n_qubits=1)
    M = MT.readout_calibration_matrix(1, nm, shots=6000, seed=7)
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    sim = AerSimulator()
    counts = sim.run(qc, shots=2000, noise_model=nm, seed_simulator=3).result().get_counts()
    raw_err = abs(counts.get("1", 0) / 2000 - 1.0)
    mit = MT.mitigate_counts(counts, M, 1)
    mit_err = abs(mit.get("1", 0) / 2000 - 1.0)
    assert mit_err < raw_err, (raw_err, mit_err)
    assert mit_err < 0.02


def test_zne_recovers_ideal():
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    bell = QuantumCircuit(2)  # no measurements; zne adds them
    bell.h(0)
    bell.cx(0, 1)
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.05, 2), ["cx"])
    zne = MT.zne_extrapolate(bell, MT.zz_expectation, nm, scales=(1, 3, 5),
                             shots=3000, seed=7)
    noisy_val = zne["values"][0]
    assert noisy_val < 1.0  # noise really hurts
    assert abs(zne["zero_noise_value"] - 1.0) < 0.08, zne


def test_fold_preserves_unitary():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    folded = MT.fold_circuit(qc, 3)
    assert _same_up_to_phase(Operator(qc).data, Operator(folded).data)
    assert folded.count_ops().get("h", 0) == 3  # H H† H


# ======================================================================
# benchmarks
# ======================================================================
def test_qv_ideal_passes_small():
    r = BM.quantum_volume_run(2, trials=8, shots=800, seed=11)
    assert r["passes"] is True, r
    assert r["quantum_volume"] == 4
    assert r["mean_heavy_prob"] > 2 / 3


def test_rb_ideal_epc_near_zero():
    r = BM.rb_1q(lengths=(1, 10, 20, 40), seqs_per_length=10, shots=400, seed=21)
    assert r["epc"] < 0.02, r
    assert r["epc"] >= 0.0


def test_rb_noisy_epc_tracks():
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.02, 1), ["u", "x", "h", "s", "z"])
    r = BM.rb_1q(lengths=(1, 10, 20, 40), seqs_per_length=10, shots=400,
                 noise_model=nm, seed=21)
    assert 0.005 < r["epc"] < 0.08, r


# ======================================================================
# hybrid runtime
# ======================================================================
def test_variational_session(tmp_path):
    from quantumos.algorithms import h2_expectation
    sess_holder = {}
    def objective(x):
        sess_holder["s"].note_quantum_eval()
        return h2_expectation(x)
    sess = VariationalSession(objective, x0=[0.1, 0.2, 0.3, 0.4],
                              name="vqe-test", maxiter=30,
                              history_path=str(tmp_path / "hist.json"))
    sess_holder["s"] = sess
    out = sess.run()
    assert out["evals"] == len(sess.history) > 0
    assert sess.quantum_evals == len(sess.history)
    assert out["value"] < 0  # H2 energy is negative
    summ = sess.summary()
    assert summ["improvement"] >= 0
    # persistence round-trip
    sess2 = VariationalSession.load(str(tmp_path / "hist.json"), objective)
    assert len(sess2.history) == len(sess.history)
    assert sess2.best["value"] == sess.best["value"]


# ======================================================================
# job history
# ======================================================================
def test_job_history_roundtrip(tmp_path):
    from quantumos import algorithms as A
    qos = QuantumOS(history_path=str(tmp_path / "jobs.db"))
    circ = A.grover_circuit(3, 5)
    jid = qos.scheduler.submit(circ, name="hist-test", shots=256)
    qos.scheduler.drain()
    rows = qos.history.list()
    assert len(rows) == 1 and rows[0]["name"] == "hist-test"
    assert rows[0]["status"] == "DONE"
    assert rows[0]["real_hw"] == 0
    rec = qos.history.get(jid)
    assert "OPENQASM" in rec["qasm"] or "qreg" in rec["qasm"]
    assert sum(rec["counts"].values()) == 256
    qos.history.close()


# ======================================================================
# visualization
# ======================================================================
def test_circuit_text():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    txt = VZ.circuit_text(qc)
    assert "h" in txt and "cx" in txt.lower() or "■" in txt or "q_0" in txt


def test_circuit_png_bytes():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    data = VZ.circuit_png(qc)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_bloch_png_and_vector():
    x, y, z = VZ.bloch_vector([1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert abs(x - 1.0) < 1e-9 and abs(y) < 1e-9 and abs(z) < 1e-9
    x, y, z = VZ.bloch_vector([1, 0])
    assert abs(z - 1.0) < 1e-9
    data = VZ.bloch_png([1 / math.sqrt(2), 1j / math.sqrt(2)])
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_histogram_png_bytes():
    data = VZ.histogram_png({"00": 500, "11": 500})
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


# ======================================================================
# annealing interface
# ======================================================================
def test_qubo_maxcut_ground_truth():
    Q = AN.qubo_from_maxcut([(0, 1), (1, 2), (0, 2)])
    r = AN.qubo_bruteforce(Q)
    assert r["energy"] == -2.0  # triangle MaxCut = 2
    assert r["classical"] is True


def test_qubo_partition_ground_truth():
    Q = AN.qubo_from_number_partition([1, 2, 3])
    r = AN.qubo_bruteforce(Q)
    assert r["energy"] == -36.0  # perfect partition exists
    # verify the sample really partitions perfectly
    s = [1 if r["sample"][i] else -1 for i in range(3)]
    assert sum(n * v for n, v in zip([1, 2, 3], s)) == 0


def test_annealing_refuses_without_token():
    b = AN.DWaveAnnealingBackend()
    assert b.is_configured() is False
    with pytest.raises(RuntimeError, match="LaunchPad"):
        b.sample_qubo({(0, 0): -1.0})
    assert "LaunchPad" in b.status()["note"]


# ======================================================================
# web + CLI integration
# ======================================================================
def test_web_visualize_routes(tmp_path):
    from quantumos.server import create_app
    qos = QuantumOS(history_path=str(tmp_path / "jobs.db"))
    app = create_app(qos)
    client = app.test_client()
    for algo in ("bell", "grover", "qft"):
        r = client.get(f"/visualize?algo={algo}")
        assert r.status_code == 200, algo
    r = client.get("/visualize?algo=nope")
    assert r.status_code == 400
    # per-job plots
    from quantumos import algorithms as A
    jid = qos.scheduler.submit(A.grover_circuit(2, 3, iterations=1),
                               name="vizjob", shots=128)
    qos.scheduler.drain()
    r = client.get(f"/jobs/{jid}/histogram.png")
    assert r.status_code == 200 and r.data[:8] == b"\x89PNG\r\n\x1a\n"
    r = client.get(f"/jobs/{jid}/diagram.png")
    assert r.status_code == 200 and r.data[:8] == b"\x89PNG\r\n\x1a\n"
    r = client.get("/jobs/99999/histogram.png")
    assert r.status_code == 404
    qos.history.close()
