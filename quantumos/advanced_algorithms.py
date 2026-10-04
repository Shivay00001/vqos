"""Advanced quantum algorithms: Simon, QPE, quantum counting, amplitude
estimation, repetition-code QEC, HHL (2x2), discrete quantum walk.

Conventions (must match quantumos/algorithms.qft_circuit, which is the
textbook QFT with qubit 0 = MOST significant bit):
  * In QPE-family circuits, counting qubit j controls U**(2**(n-1-j)).
  * Counts keys are qiskit big-endian: leftmost char = highest classical bit.
  * "Exotic" unitaries (controlled-U powers, shifts, HHL rotations) are
    embedded as explicit matrices via UnitaryGate: numerically exact and
    Aer-compatible (the 'unitary' instruction). This is the same honest
    pattern as cryptanalysis.py — no canned results anywhere.

Honest limits are stated per algorithm in docstrings.
"""

import logging
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

from . import algorithms as A

log = logging.getLogger("quantumos.advanced_algorithms")


# --------------------------------------------------------------------------
# matrix helpers
# --------------------------------------------------------------------------
def controlled_matrix(U):
    """Controlled-U as an explicit matrix; control = low bit (first qubit
    in the append list), matching the pattern used in cryptanalysis.py."""
    p0 = np.array([[1, 0], [0, 0]], dtype=complex)
    p1 = np.array([[0, 0], [0, 1]], dtype=complex)
    d = U.shape[0]
    return np.kron(np.eye(d, dtype=complex), p0) + np.kron(U, p1)


def multi_controlled_matrix(U, n_controls, ctrl_state):
    """Full matrix for n_controls + target qubits.

    Qubit order in the append list: [c0, c1, ..., t] with c0 = LSB.
    ctrl_state: int whose bit j (LSB-first) is the required value of c_j.
    """
    d = U.shape[0]
    dim_c = 2 ** n_controls
    M = np.zeros((d * dim_c, d * dim_c), dtype=complex)
    for cs in range(dim_c):
        block = U if cs == ctrl_state else np.eye(d, dtype=complex)
        proj = np.zeros((dim_c, dim_c), dtype=complex)
        proj[cs, cs] = 1.0
        M += np.kron(block, proj)  # target = high bits, controls = low bits
    return M


def bitrev_int(x, n):
    """Bit-reverse the n-bit integer x."""
    return int(format(x, f"0{n}b")[::-1], 2)


def sample_counts_statevector(qc, shots, seed=7):
    """Exact-statevector sampling (deterministic given seed)."""
    qc2 = qc.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc2)
    rng = np.random.default_rng(seed)
    probs = np.abs(sv.data) ** 2
    probs /= probs.sum()
    idx = rng.choice(len(probs), size=shots, p=probs)
    n = qc.num_clbits
    counts = {}
    for i in idx:
        b = format(int(i) & ((1 << n) - 1), f"0{n}b")  # clbit j = bit j
        counts[b] = counts.get(b, 0) + 1
    return counts


# --------------------------------------------------------------------------
# Simon's algorithm
# --------------------------------------------------------------------------
def simon_circuit(s):
    """Simon's problem for hidden string s (nonzero binary string).

    Oracle implements f(x) = x XOR (x_k * s), k = first 1-bit of s,
    which is 2-to-1 with f(x) = f(x XOR s). Each shot yields y with y.s = 0.
    """
    n = len(s)
    if any(c not in "01" for c in s) or "1" not in s:
        raise ValueError("s must be a nonzero binary string")
    k = s.index("1")
    qc = QuantumCircuit(2 * n, n)
    qc.h(range(n))
    for i in range(n):
        qc.cx(i, n + i)          # copy x into the output register
    for i, bit in enumerate(s):
        if bit == "1":
            qc.cx(k, n + i)      # XOR (x_k * s); i=k term zeroes y_k, correct
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def simon_find_hidden(counts, n):
    """Recover s from Simon measurement counts via GF(2) nullspace.

    Returns the hidden string in qubit order (s[i] <-> qubit i), or None
    if the samples don't constrain a unique nonzero string yet.
    """
    rows = []
    for key in counts:
        y = [int(key[n - 1 - i]) for i in range(n)]  # qubit order
        if any(y) and y not in rows:
            rows.append(y)
    mat = [r[:] for r in rows]
    pivots, r = [], 0
    for c in range(n):
        piv = next((i for i in range(r, len(mat)) if mat[i][c]), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(len(mat)):
            if i != r and mat[i][c]:
                mat[i] = [(a + b) % 2 for a, b in zip(mat[i], mat[r])]
        pivots.append(c)
        r += 1
    free = [c for c in range(n) if c not in pivots]
    if not free:
        return None
    s = [0] * n
    s[free[0]] = 1
    for ri, c in enumerate(pivots):
        s[c] = sum(mat[ri][f] * s[f] for f in free) % 2
    return "".join(str(b) for b in s)


def simon_run(s, shots=400, seed=7):
    """Full Simon run: circuit -> samples -> recovered string."""
    qc = simon_circuit(s)
    counts = sample_counts_statevector(qc, shots, seed)
    found = simon_find_hidden(counts, len(s))
    return {"hidden": s, "found": found, "success": found == s, "counts": counts}


# --------------------------------------------------------------------------
# Quantum Phase Estimation (standalone)
# --------------------------------------------------------------------------
def qpe_circuit(unitary, n_count, state_prep=None):
    """QPE for a unitary given as a matrix.

    unitary: d x d array. state_prep: QuantumCircuit preparing an
    eigenstate on log2(d) qubits (appended before the controlled powers),
    or None (defaults to |0..0>, only sensible if that is an eigenstate).
    Counting qubit j controls U**(2**(n_count-1-j))  [qubit 0 = MSB].
    """
    unitary = np.asarray(unitary, dtype=complex)
    d = unitary.shape[0]
    m = int(round(math.log2(d)))
    if 2 ** m != d:
        raise ValueError("unitary dimension must be a power of 2")
    qc = QuantumCircuit(n_count + m, n_count)
    if state_prep is not None:
        qc.compose(state_prep, qubits=range(n_count, n_count + m), inplace=True)
    qc.h(range(n_count))
    for j in range(n_count):
        Uj = np.linalg.matrix_power(unitary, 2 ** (n_count - 1 - j))
        qc.append(UnitaryGate(controlled_matrix(Uj)), [j] + list(range(n_count, n_count + m)))
    qc.barrier()
    qc.compose(A.qft_circuit(n_count).inverse(), qubits=range(n_count), inplace=True)
    qc.measure(range(n_count), range(n_count))
    return qc


def qpe_estimate_phase(counts, n_count):
    """Dominant counts key -> (phase in [0,1), integer s, key).

    Key is big-endian (leftmost = qubit n-1 = LSB of s), so s = int(key[::-1], 2).
    """
    key = max(counts, key=lambda k: counts[k])
    s = int(key[::-1], 2)
    return s / 2 ** n_count, s, key


# --------------------------------------------------------------------------
# Quantum counting (QPE on the Grover operator)
# --------------------------------------------------------------------------
def _grover_unitary(n, marked):
    """Grover iteration G = D*O as an explicit matrix (diffuser x oracle)."""
    N = 2 ** n
    O = np.eye(N, dtype=complex)
    O[marked, marked] = -1.0
    s = np.full(N, 1 / math.sqrt(N), dtype=complex)
    D = 2 * np.outer(s, s.conj()) - np.eye(N, dtype=complex)
    return D @ O


def quantum_counting_circuit(n, marked, t):
    """Count marked items among 2**n via QPE on the Grover operator."""
    if not (0 <= marked < 2 ** n):
        raise ValueError("marked out of range")
    G = _grover_unitary(n, marked)
    qc = QuantumCircuit(t + n, t)
    qc.h(range(t))            # counting register
    qc.h(range(t, t + n))     # Grover register starts in |+>^n
    for j in range(t):
        Gj = np.linalg.matrix_power(G, 2 ** (t - 1 - j))
        qc.append(UnitaryGate(controlled_matrix(Gj)), [j] + list(range(t, t + n)))
    qc.barrier()
    qc.compose(A.qft_circuit(t).inverse(), qubits=range(t), inplace=True)
    qc.measure(range(t), range(t))
    return qc


def quantum_counting_estimate(counts, t, n):
    """Counts -> estimated number of marked items M (M = N sin^2(pi s/2^t))."""
    key = max(counts, key=lambda k: counts[k])
    s = int(key[::-1], 2)
    s = min(s, 2 ** t - s)  # theta and 2pi - theta give the same M
    N = 2 ** n
    return int(round(N * math.sin(math.pi * s / 2 ** t) ** 2))


def quantum_counting_run(n, marked, t=6, shots=600, seed=7):
    qc = quantum_counting_circuit(n, marked, t)
    counts = sample_counts_statevector(qc, shots, seed)
    est = quantum_counting_estimate(counts, t, n)
    return {"n": n, "marked": marked, "true_M": 1, "estimated_M": est,
            "success": est == 1, "counts": counts}


# --------------------------------------------------------------------------
# Amplitude estimation
# --------------------------------------------------------------------------
def amplitude_estimation_circuit(A_mat, t):
    """Estimate a = |<1|psi>|^2 where |psi> = A|0> (last qubit = target).

    Runs QPE on Q = -A S_0 A^dagger S_chi; a = sin^2(pi s / 2^t).
    A_mat: explicit unitary matrix (numerically exact).
    """
    A_mat = np.asarray(A_mat, dtype=complex)
    d = A_mat.shape[0]
    m = int(round(math.log2(d)))
    if 2 ** m != d:
        raise ValueError("A dimension must be a power of 2")
    # S_chi: flip phase of |..1> (Z on the last = highest qubit)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    S_chi = np.kron(Z, np.eye(d // 2, dtype=complex))
    # S_0 = I - 2|0><0|
    S_0 = np.eye(d, dtype=complex)
    S_0[0, 0] = -1.0
    Q = -A_mat @ S_0 @ A_mat.conj().T @ S_chi
    qc = QuantumCircuit(t + m, t)
    qc.append(UnitaryGate(A_mat), list(range(t, t + m)))  # prepare A|0>
    qc.h(range(t))
    for j in range(t):
        Qj = np.linalg.matrix_power(Q, 2 ** (t - 1 - j))
        qc.append(UnitaryGate(controlled_matrix(Qj)), [j] + list(range(t, t + m)))
    qc.barrier()
    qc.compose(A.qft_circuit(t).inverse(), qubits=range(t), inplace=True)
    qc.measure(range(t), range(t))
    return qc


def amplitude_estimation_run(A_mat, t=6, shots=600, seed=7):
    """Returns estimated a and the true a = |<1|A|0>|^2."""
    A_mat = np.asarray(A_mat, dtype=complex)
    m = int(round(math.log2(A_mat.shape[0])))
    psi = A_mat[:, 0]
    true_a = float(abs(psi[-1]) ** 2)  # last basis state = |..1>
    qc = amplitude_estimation_circuit(A_mat, t)
    counts = sample_counts_statevector(qc, shots, seed)
    key = max(counts, key=lambda k: counts[k])
    s = int(key[::-1], 2)
    s = min(s, 2 ** t - s)
    est = math.sin(math.pi * s / 2 ** t) ** 2
    return {"true_a": true_a, "estimated_a": est,
            "abs_error": abs(est - true_a), "counts": counts}


# --------------------------------------------------------------------------
# Repetition-code error correction (3-qubit bit-flip code)
# --------------------------------------------------------------------------
def repetition_encode_circuit(bit=0):
    """Encode |bit> -> |bit,bit,bit>."""
    if bit not in (0, 1):
        raise ValueError("bit must be 0 or 1")
    qc = QuantumCircuit(3)
    if bit:
        qc.x(0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    return qc


def repetition_code_logical_error(p):
    """EXACT logical error rate of the 3-qubit bit-flip code under
    independent bit-flip probability p per physical qubit.

    Enumerates all 2^3 error patterns: syndrome -> correct -> majority
    decode. No sampling noise — this is the exact value
    (3 p^2 (1-p) + p^3). Returns dict with logical vs physical rates.
    """
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0,1]")
    logical = 0.0
    for b in (0, 1):
        for e0 in (0, 1):
            for e1 in (0, 1):
                for e2 in (0, 1):
                    pe = ((p if e0 else 1 - p) * (p if e1 else 1 - p)
                          * (p if e2 else 1 - p))
                    bits = [b ^ e0, b ^ e1, b ^ e2]
                    s0, s1 = bits[0] ^ bits[1], bits[1] ^ bits[2]
                    corr = bits[:]
                    if (s0, s1) == (1, 0):
                        corr[0] ^= 1
                    elif (s0, s1) == (1, 1):
                        corr[1] ^= 1
                    elif (s0, s1) == (0, 1):
                        corr[2] ^= 1
                    decoded = 1 if sum(corr) >= 2 else 0
                    if decoded != b:
                        logical += 0.5 * pe  # average over the two inputs
    return {
        "physical_error_rate": p,
        "logical_error_rate": logical,
        "improvement_factor": (p / logical) if logical > 0 else float("inf"),
        "helps": logical < p,
    }


# --------------------------------------------------------------------------
# HHL for 2x2 (minimal honest demo)
# --------------------------------------------------------------------------
def hhl_2x2_circuit():
    """HHL solving A x = b for A=[[1.5,0.5],[0.5,1.5]], b=|0>.

    Eigenvalues of A are exactly 1 and 2, so with evolution time t=pi the
    QPE phases (1/2 -> '10', 0 -> '00') are exact on 2 clock qubits.
    Registers: ancilla q0, clock q1(MSB) q2, system q3.
    Output: conditioned on ancilla=1, system ~= A^{-1}b / ||A^{-1}b||.

    Honest limits: real HHL needs deep controlled-evolution circuits and
    QRAM state preparation; this shows the principle at minimal scale.
    """
    from scipy.linalg import expm

    A_mat = np.array([[1.5, 0.5], [0.5, 1.5]], dtype=complex)
    U = expm(1j * A_mat * math.pi)
    n_c = 2
    qc = QuantumCircuit(4)  # q0 ancilla, q1 q2 clock, q3 system
    # |b> = |0> on system (already); QPE of U
    qc.h([1, 2])
    for j in range(n_c):
        Uj = np.linalg.matrix_power(U, 2 ** (n_c - 1 - j))
        qc.append(UnitaryGate(controlled_matrix(Uj)), [1 + j, 3])
    qc.barrier()
    qc.compose(A.qft_circuit(n_c).inverse(), qubits=[1, 2], inplace=True)
    # eigenvalue inversion: Ry(2 arcsin(C/lambda)) on ancilla, C=1.
    # The clock holds s with phase = s/2^n = lambda*t/(2*pi); here t=pi,
    # so lambda = s/2 — except s=0, where the phase wrapped: e^{i*2*pi}=1
    # is measured as phase 0, so s=0 means lambda=2 here. (In general HHL
    # needs eigenvalues in a known range to resolve this wrap ambiguity.)
    C = 1.0
    s_to_lam = {2: 1.0, 0: 2.0}
    for s_val, lam in s_to_lam.items():
        angle = 2 * math.asin(min(1.0, C / lam))
        RY = np.array([[math.cos(angle / 2), -math.sin(angle / 2)],
                       [math.sin(angle / 2), math.cos(angle / 2)]], dtype=complex)
        # clock: q1=MSB, q2=LSB; matrix on [1,2,0] wants q1 as LSB.
        ctrl_state = bitrev_int(s_val, n_c)
        qc.append(UnitaryGate(multi_controlled_matrix(RY, 2, ctrl_state)), [1, 2, 0])
    qc.barrier()
    # Uncompute QPE properly: inverse of (H, controlled-U powers, IQFT)
    # = QFT, then daggered controlled-U powers in reverse, then H.
    qc.compose(A.qft_circuit(n_c), qubits=[1, 2], inplace=True)
    for j in reversed(range(n_c)):
        Uj_dag = np.linalg.matrix_power(U, 2 ** (n_c - 1 - j)).conj().T
        qc.append(UnitaryGate(controlled_matrix(Uj_dag)), [1 + j, 3])
    qc.h([1, 2])
    return qc


def hhl_2x2_run():
    """Run HHL, post-select ancilla=1, compare system state to A^{-1}b."""
    qc = hhl_2x2_circuit()
    sv = Statevector(qc)
    # post-select ancilla (q0, LSB) = 1; clock should be back at |00>
    amps = {}
    for idx, amp in enumerate(sv.data):
        if (idx & 1) == 1 and ((idx >> 1) & 0b11) == 0:
            sys_bit = (idx >> 3) & 1
            amps[sys_bit] = amps.get(sys_bit, 0.0) + abs(amp) ** 2
    p1 = amps.get(0, 0.0) + amps.get(1, 0.0)
    if p1 == 0:
        raise RuntimeError("HHL post-selection failed (ancilla=1 never observed)")
    got = np.array([math.sqrt(amps.get(0, 0.0) / p1), math.sqrt(amps.get(1, 0.0) / p1)])
    # relative sign from amplitudes (state is real here)
    vec = np.array([sv.data[0b0001], sv.data[0b1001]], dtype=complex)
    vec = vec / np.linalg.norm(vec)
    A_mat = np.array([[1.5, 0.5], [0.5, 1.5]])
    x = np.linalg.solve(A_mat, np.array([1.0, 0.0]))
    x = x / np.linalg.norm(x)
    fidelity = float(abs(np.vdot(vec, x)) ** 2)
    return {
        "solution": [float(v) for v in x],
        "fidelity": fidelity,
        "success_probability": float(p1),
        "success": fidelity > 0.999,
    }


# --------------------------------------------------------------------------
# Discrete-time quantum walk on a cycle
# --------------------------------------------------------------------------
def quantum_walk_circuit(n_positions=16, steps=10):
    """Hadamard walk on a cycle of n_positions (power of 2).

    Qubit 0 = coin; qubits 1..m = position. Each step: H on coin, then
    controlled shift (|0>_c -> +1, |1>_c -> -1 mod n_positions).
    """
    m = int(round(math.log2(n_positions)))
    if 2 ** m != n_positions:
        raise ValueError("n_positions must be a power of 2")
    qc = QuantumCircuit(1 + m)
    S_plus = np.zeros((n_positions, n_positions), dtype=complex)
    S_minus = np.zeros((n_positions, n_positions), dtype=complex)
    for i in range(n_positions):
        S_plus[(i + 1) % n_positions, i] = 1.0
        S_minus[(i - 1) % n_positions, i] = 1.0
    p0 = np.array([[1, 0], [0, 0]], dtype=complex)
    p1 = np.array([[0, 0], [0, 1]], dtype=complex)
    shift = np.kron(S_plus, p0) + np.kron(S_minus, p1)  # coin = low bit
    for _ in range(steps):
        qc.h(0)
        qc.append(UnitaryGate(shift), list(range(1 + m)))
        qc.barrier()
    return qc


def quantum_walk_distribution(n_positions=16, steps=10):
    """Position distribution after the walk (coin traced out)."""
    qc = quantum_walk_circuit(n_positions, steps)
    sv = Statevector(qc)
    probs = np.abs(sv.data) ** 2
    dist = np.zeros(n_positions)
    for idx, p in enumerate(probs):
        pos = idx >> 1  # coin = LSB
        dist[pos] += p
    return dist


def classical_walk_distribution(n_positions=16, steps=10):
    """Classical symmetric random walk on the same cycle (exact)."""
    d = np.zeros(n_positions)
    d[0] = 1.0
    for _ in range(steps):
        nd = np.zeros(n_positions)
        for i in range(n_positions):
            nd[(i + 1) % n_positions] += 0.5 * d[i]
            nd[(i - 1) % n_positions] += 0.5 * d[i]
        d = nd
    return d


def _circular_variance(dist):
    n = len(dist)
    # distance on the cycle from origin, mapped to (-n/2, n/2]
    idx = np.arange(n)
    signed = np.where(idx <= n // 2, idx, idx - n)
    mean = float(np.sum(signed * dist))
    return float(np.sum(((signed - mean) ** 2) * dist))


def quantum_walk_run(n_positions=16, steps=10):
    """Compare quantum vs classical spread: the quantum walk goes ballistic
    (variance ~ t^2) while the classical walk diffuses (variance ~ t)."""
    qd = quantum_walk_distribution(n_positions, steps)
    cd = classical_walk_distribution(n_positions, steps)
    qv, cv = _circular_variance(qd), _circular_variance(cd)
    return {
        "quantum_variance": qv,
        "classical_variance": cv,
        "ballistic": qv > cv,
        "quantum_distribution": [float(x) for x in qd],
    }
