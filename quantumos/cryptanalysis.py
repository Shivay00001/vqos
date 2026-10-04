"""Quantum Cryptanalysis Lab — EDUCATIONAL toy-scale demos ONLY.

What this module shows:
  * Shor's algorithm factoring tiny numbers (15, 21, 33) — the *principle*
    behind RSA being quantum-vulnerable.
  * Grover's algorithm finding a 4-digit PIN / toy-hash preimage — the
    *principle* behind the quadratic speedup against symmetric crypto.
  * A classical-vs-quantum security-bits table for common algorithms.

What this module is NOT:
  * NOT a password cracker. NOT a hacking tool. Every demo runs on
    toy-scale inputs (tiny N, 4-digit PINs, 8-bit toy hashes) on a local
    simulator. Real RSA-2048 / bcrypt / SHA-256 are untouched by this code,
    and no code path here accepts a real hash or real password target.

Honest limits (repeated in every demo output):
  * Breaking real RSA-2048 with Shor needs millions of physical qubits with
    error correction — roughly a million times beyond today's machines.
  * Grover only gives a *quadratic* speedup: SHA-256 drops from 256-bit to
    128-bit security — still far beyond brute force.
  * Quantum-safe crypto exists: NIST standards ML-KEM (Kyber), ML-DSA
    (Dilithium), SLH-DSA (SPHINCS+).
"""

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

from . import algorithms as A
from . import analysis as az

POST_QUANTUM_NOTE = (
    "Quantum-safe alternative: NIST standards ML-KEM (Kyber) for encryption, "
    "ML-DSA (Dilithium) / SLH-DSA (SPHINCS+) for signatures — lattice/hash-based, "
    "no known quantum attack."
)

SHOR_REALITY_NOTE = (
    "Real RSA-2048 needs ~millions of physical (error-corrected) qubits to break "
    "with Shor — this %d-bit demo shows the principle only."
)

GROVER_REALITY_NOTE = (
    "Real bcrypt/SHA-256 passwords cannot be broken by this simulator — "
    "this demo shows the quadratic speedup principle, not a hacking tool."
)


# --------------------------------------------------------------------------
# Generic Shor order-finding for small N (numerical modular multiplication)
# --------------------------------------------------------------------------
def shor_generic_circuit(N, a=2, n_count=None):
    """Order-finding circuit for small odd composite N.

    Controlled-U^(2^j) with U|x> = |a*x mod N> are built as numerical
    permutation unitaries (fine at toy scale; a real implementation would
    compile modular arithmetic into gates). Simulated via Statevector
    sampling because Aer has no 'c-unitary' instruction.
    """
    if N % 2 == 0:
        raise ValueError("N must be odd")
    if math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N")
    n_work = (N - 1).bit_length()
    if n_count is None:
        n_count = 2 * n_work
    qc = QuantumCircuit(n_count + n_work, n_count)
    count = list(range(n_count))
    work = list(range(n_count, n_count + n_work))
    qc.x(work[0])  # |1>
    qc.h(count)
    dim = 2 ** n_work
    for j in range(n_count):
        aj = pow(a, 2 ** j, N)
        U = np.zeros((dim, dim), dtype=complex)
        for x in range(dim):
            U[(aj * x) % N if x < N else x, x] = 1.0
        # Controlled-U as an explicit block matrix (fast: avoids the
        # exponential cost of UnitaryGate.control() at this size).
        # Qiskit little-endian: first qubit in the list is the LSB, so
        # CU = I x |0><0| + U x |1><1| with the control as the low bit.
        proj0 = np.array([[1, 0], [0, 0]], dtype=complex)
        proj1 = np.array([[0, 0], [0, 1]], dtype=complex)
        CU = np.kron(np.eye(dim, dtype=complex), proj0) + np.kron(U, proj1)
        qc.append(UnitaryGate(CU, label=f"c-U^2^{j}"), [count[j]] + work)
    qc.barrier()
    # inverse QFT inline (same pattern as algorithms.qft_circuit)
    qc.compose(A.qft_circuit(n_count).inverse(), qubits=count, inplace=True)
    qc.measure(count, range(n_count))
    return qc


def _sample_counts_statevector(qc, shots, seed):
    """Sample measurement counts via Statevector (supports c-unitary)."""
    qc2 = qc.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc2)
    rng = np.random.default_rng(seed)
    probs = np.abs(sv.data) ** 2
    probs /= probs.sum()
    idx = rng.choice(len(probs), size=shots, p=probs)
    n = qc.num_clbits
    counts = {}
    for i in idx:
        # statevector index is little-endian: low n bits = QPE integer s
        # (count[j] -> clbit j -> bit j of s); display big-endian.
        s = int(i) & ((1 << n) - 1)
        b = format(s, f"0{n}b")
        counts[b] = counts.get(b, 0) + 1
    return counts


def shor_generic_factors(counts, N, a=2, n_count=None):
    """Classical post-processing: continued fractions -> order -> factors."""
    if n_count is None:
        # infer from bitstring length
        n_count = len(next(iter(counts)))
    found = set()
    for bitstr in sorted(counts, key=lambda k: -counts[k]):
        s = int(bitstr, 2)
        if s == 0:
            continue
        num, den = s, 2 ** n_count
        p0, p1, q0, q1 = 0, 1, 1, 0
        aa, b = num, den
        while b:
            q = aa // b
            p0, p1 = p1, q * p1 + p0
            q0, q1 = q1, q * q1 + q0
            aa, b = b, aa - q * b
            r = q1
            if r <= 1 or r % 2 == 1 or r > N:
                continue
            if pow(a, r, N) != 1:
                continue
            for f in (math.gcd(pow(a, r // 2) - 1, N),
                      math.gcd(pow(a, r // 2) + 1, N)):
                if 1 < f < N:
                    found.add(f)
    return sorted(found)


def shor_demo(N, a=2, shots=2048, seed=7, n_count=None):
    """Run the Shor toy demo for N; returns dict with factors + honest notes.

    Tries a in (2, 5, 7) until factors are found — like real Shor, which
    picks a random a (some choices, e.g. a=2 for N=33 with 2^5 = -1 mod 33,
    can never yield factors).
    """
    n_c = n_count if n_count is not None else 2 * (N - 1).bit_length()
    tried = []
    factors, used_a, top = [], a, []
    for cand in dict.fromkeys([a, 2, 5, 7]):
        if math.gcd(cand, N) != 1:
            tried.append(cand)
            continue
        qc = shor_generic_circuit(N, cand, n_c)
        counts = _sample_counts_statevector(qc, shots, seed)
        factors = shor_generic_factors(counts, N, cand, n_c)
        tried.append(cand)
        top = az.top_k(counts)
        if factors:
            used_a = cand
            break
    return {
        "N": N,
        "a": used_a,
        "a_tried": tried,
        "qubits": shor_generic_circuit(N, used_a, n_c).num_qubits,
        "factors": factors,
        "top_counts": top,
        "reality_note": SHOR_REALITY_NOTE % N.bit_length(),
        "post_quantum": POST_QUANTUM_NOTE,
    }


# --------------------------------------------------------------------------
# Grover demos: 4-digit PIN + toy-hash preimage
# --------------------------------------------------------------------------
def grover_pin_demo(pin, shots=512, seed=7):
    """Find a 4-digit PIN with Grover on 14 qubits (2^14 = 16384 >= 10000).

    The oracle marks the basis state |pin> — a stand-in for a compiled
    PIN-check circuit. Classical brute force needs ~5,000 tries on average;
    Grover needs ~100 iterations (quadratic speedup).
    """
    if not (0 <= pin <= 9999):
        raise ValueError("pin must be a 4-digit number 0..9999")
    n = 14
    qc = A.grover_circuit(n, marked=pin)
    return _grover_run(qc, n, pin, shots, seed, kind="pin")


def toy_hash(x):
    """8-bit toy hash (Knuth multiplicative) — demo only, NOT cryptographic."""
    return ((x * 2654435761) & 0xFFFFFFFF) % 256


def grover_hash_preimage_demo(target_digest=None, preimage=None, shots=512, seed=7):
    """Grover preimage search on the 8-bit toy hash.

    Give either a known preimage (we compute its digest) or a digest whose
    preimage we planted. The oracle marks |preimage> as a stand-in for the
    compiled hash-check circuit.
    """
    if preimage is None and target_digest is None:
        preimage = 173
    if preimage is not None:
        target_digest = toy_hash(preimage)
    else:
        # find one preimage of the digest by tiny brute force (toy scale)
        preimage = next(x for x in range(256) if toy_hash(x) == target_digest)
    n = 8
    qc = A.grover_circuit(n, marked=preimage)
    out = _grover_run(qc, n, preimage, shots, seed, kind="hash-preimage")
    out["target_digest"] = target_digest
    out["toy_hash_note"] = "8-bit Knuth multiplicative hash — demo only, not cryptographic."
    return out


def _grover_run(qc, n, marked, shots, seed, kind):
    from . import QuantumKernel

    kernel = QuantumKernel(seed=seed)
    res = kernel.run(qc, shots=shots)
    assert res["ok"], res.get("error")
    key, share = az.dominant_pattern(res["counts"])
    found = int(key, 2)
    iterations = A.grover_iterations(n)
    return {
        "kind": kind,
        "n_qubits": n,
        "search_space": 2 ** n,
        "marked": marked,
        "found": found,
        "dominant_share": share,
        "grover_iterations": iterations,
        "classical_avg_tries": 2 ** (n - 1),
        "success": found == marked and share > 0.9,
        "reality_note": GROVER_REALITY_NOTE,
        "post_quantum": POST_QUANTUM_NOTE,
    }


# --------------------------------------------------------------------------
# Classical vs quantum security bits
# --------------------------------------------------------------------------
def hash_security_table():
    """(algorithm, classical_bits, quantum_bits, note). Quantum = Grover/Shor."""
    return [
        ("AES-128", 128, 64, "Grover halves symmetric key strength"),
        ("AES-256", 256, 128, "still safe — 128-bit quantum security"),
        ("SHA-256", 256, 128, "preimage: Grover halves bits"),
        ("SHA-384", 384, 192, "Grover halves bits"),
        ("SHA-512", 512, 256, "Grover halves bits"),
        ("SHA3-256", 256, 128, "Grover halves bits"),
        ("bcrypt cost 12", 74, 37, "effective work 2^74 -> ~2^37 quantum ops; raise cost"),
        ("RSA-2048", 112, 0, "BROKEN by Shor — migrate now"),
        ("ECC P-256", 128, 0, "BROKEN by Shor — migrate now"),
        ("DH-2048", 112, 0, "BROKEN by Shor — migrate now"),
        ("ML-KEM-1024 (Kyber)", 256, 256, "NIST FIPS 203 — quantum-safe"),
        ("ML-DSA (Dilithium)", 256, 256, "NIST FIPS 204 — quantum-safe"),
        ("SLH-DSA (SPHINCS+)", 256, 256, "NIST FIPS 205 — quantum-safe"),
    ]


def format_hash_table():
    rows = hash_security_table()
    lines = [f"{'algorithm':28s} {'classical':>9s} {'quantum':>7s}  note",
             "-" * 90]
    for name, c, q, note in rows:
        qstr = "BROKEN" if q == 0 else str(q)
        lines.append(f"{name:28s} {c:>9d} {qstr:>7s}  {note}")
    lines.append("")
    lines.append("Quantum-safe: " + POST_QUANTUM_NOTE)
    return "\n".join(lines)
