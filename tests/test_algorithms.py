"""Algorithm correctness tests — every algorithm vs its known expected outcome."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantumos import QuantumKernel
from quantumos import algorithms as A
from quantumos import analysis as az

kernel = QuantumKernel(seed=123)
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def test_deutsch_jozsa():
    for oracle, expect_zero in (("constant", True), ("balanced", False)):
        qc = A.deutsch_jozsa_circuit(3, oracle)
        res = kernel.run(qc, shots=512)
        assert res["ok"], res.get("error")
        key, share = az.dominant_pattern(res["counts"])
        check(f"deutsch-jozsa/{oracle}",
              (key == "000") == expect_zero and share > 0.95,
              f"dominant={key} ({share:.0%})")


def test_bernstein_vazirani():
    secret = "1011"
    qc = A.bernstein_vazirani_circuit(secret)
    res = kernel.run(qc, shots=512)
    assert res["ok"], res.get("error")
    key, share = az.dominant_pattern(res["counts"])
    check("bernstein-vazirani", key == A.bv_expected_key(secret) and share > 0.95,
          f"found={key} ({share:.0%})")


def test_grover():
    n, marked = 4, 5
    qc = A.grover_circuit(n, marked)
    res = kernel.run(qc, shots=1024)
    assert res["ok"], res.get("error")
    key = A.grover_expected_key(n, marked)
    prob = az.success_probability(res["counts"], key)
    check("grover-16-items", prob > 0.9, f"P(marked)={prob:.1%}")


def test_qft_roundtrip():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, state_fidelity

    prep = QuantumCircuit(3)
    prep.x(0)
    prep.h(1)
    full = prep.compose(A.qft_circuit(3)).compose(A.qft_circuit(3).inverse())
    fid = state_fidelity(Statevector(full), Statevector(prep))
    check("qft-then-inverse-is-identity", fid > 0.999, f"fidelity={fid:.6f}")


def test_teleportation():
    for s in ("one", "plus", "custom"):
        fid = A.teleportation_fidelity(s)
        check(f"teleportation/{s}", fid > 0.999, f"fidelity={fid:.6f}")


def test_superdense():
    for bits in ("00", "01", "10", "11"):
        qc = A.superdense_circuit(bits)
        res = kernel.run(qc, shots=256)
        assert res["ok"], res.get("error")
        key, share = az.dominant_pattern(res["counts"])
        check(f"superdense/{bits}", key == A.superdense_expected_key(bits) and share > 0.95,
              f"decoded={key}")


def test_vqe_h2():
    out = A.vqe_h2()
    check("vqe-h2", out["abs_error"] < 0.02,
          f"E={out['energy']:.6f} exact={out['exact_energy']:.6f} err={out['abs_error']:.2e}")


def test_qaoa_maxcut():
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
    out = A.qaoa_maxcut(edges, p=2)
    check("qaoa-maxcut-6node", out["approx_ratio"] >= 0.75,
          f"expected_cut={out['expected_cut']:.2f} optimum={out['optimum']} ratio={out['approx_ratio']:.1%}")


def test_shor_15():
    qc = A.shor_15_circuit()
    res = kernel.run(qc, shots=2048)
    assert res["ok"], res.get("error")
    factors = A.shor_15_factors(res["counts"])
    check("shor-15-factors", factors == [3, 5], f"factors={factors}")


if __name__ == "__main__":
    print("== algorithm tests ==")
    test_deutsch_jozsa()
    test_bernstein_vazirani()
    test_grover()
    test_qft_roundtrip()
    test_teleportation()
    test_superdense()
    test_vqe_h2()
    test_qaoa_maxcut()
    test_shor_15()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
