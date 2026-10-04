"""Quantum algorithm library: ready-to-run textbook algorithms.

Every builder returns a qiskit QuantumCircuit. Correctness is verified in
tests/test_algorithms.py against known expected outcomes.

Included: Deutsch-Jozsa, Bernstein-Vazirani, Grover, QFT, teleportation,
superdense coding, VQE (H2), QAOA (MaxCut), Shor (N=15 demo only).
"""

import logging
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

log = logging.getLogger("quantumos.algorithms")


# --------------------------------------------------------------------------
# tiny deterministic optimizer (no scipy dependency)
# --------------------------------------------------------------------------
def nelder_mead(f, x0, step=0.3, maxiter=300, tol=1e-7):
    """Minimize f (callable on 1-D array). Returns (best_x, best_f)."""
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    simplex = [x0] + [x0 + step * np.eye(n)[i] for i in range(n)]
    vals = [float(f(x)) for x in simplex]
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    for _ in range(maxiter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if max(vals) - min(vals) < tol:
            break
        x0b = np.mean(simplex[:-1], axis=0)
        xr = x0b + alpha * (x0b - simplex[-1])
        fr = float(f(xr))
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = x0b + gamma * (xr - x0b)
            fe = float(f(xe))
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = x0b + rho * (simplex[-1] - x0b)
            fc = float(f(xc))
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                simplex = [simplex[0]] + [simplex[0] + sigma * (x - simplex[0]) for x in simplex[1:]]
                vals = [float(f(x)) for x in simplex]
    i = int(np.argmin(vals))
    return simplex[i], vals[i]


# --------------------------------------------------------------------------
# Deutsch-Jozsa
# --------------------------------------------------------------------------
def deutsch_jozsa_circuit(n=3, oracle="balanced"):
    """f constant (do nothing) or balanced (parity via CNOT ladder)."""
    if oracle not in ("constant", "balanced"):
        raise ValueError("oracle must be 'constant' or 'balanced'")
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    qc.barrier()
    if oracle == "balanced":
        for i in range(n):
            qc.cx(i, n)
    qc.barrier()
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


# --------------------------------------------------------------------------
# Bernstein-Vazirani
# --------------------------------------------------------------------------
def bernstein_vazirani_circuit(secret="1011"):
    """Find hidden bit-string s with one oracle query. secret[i] <-> qubit i."""
    n = len(secret)
    if any(c not in "01" for c in secret):
        raise ValueError("secret must be a binary string")
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    qc.barrier()
    for i, bit in enumerate(secret):
        if bit == "1":
            qc.cx(i, n)
    qc.barrier()
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def bv_expected_key(secret):
    """qiskit counts keys are big-endian: leftmost char = highest qubit."""
    return secret[::-1]


# --------------------------------------------------------------------------
# Grover search
# --------------------------------------------------------------------------
def grover_iterations(n_qubits, n_marked=1):
    N = 2 ** n_qubits
    return max(1, round((math.pi / 4) * math.sqrt(N / n_marked)))


def grover_circuit(n_qubits=4, marked=5, iterations=None):
    """Search 2**n_qubits items for `marked` (int)."""
    if not (0 <= marked < 2 ** n_qubits):
        raise ValueError("marked out of range")
    iterations = iterations if iterations is not None else grover_iterations(n_qubits)
    qc = QuantumCircuit(n_qubits, n_qubits)
    qc.h(range(n_qubits))

    def _phase_flip():
        for i in range(n_qubits):
            if not (marked >> i) & 1:
                qc.x(i)
        qc.h(n_qubits - 1)
        qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
        qc.h(n_qubits - 1)
        for i in range(n_qubits):
            if not (marked >> i) & 1:
                qc.x(i)

    for _ in range(iterations):
        _phase_flip()          # oracle
        qc.barrier()
        qc.h(range(n_qubits))  # diffuser
        qc.x(range(n_qubits))
        qc.h(n_qubits - 1)
        qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
        qc.h(n_qubits - 1)
        qc.x(range(n_qubits))
        qc.h(range(n_qubits))
        qc.barrier()
    qc.measure(range(n_qubits), range(n_qubits))
    return qc


def grover_expected_key(n_qubits, marked):
    return format(marked, f"0{n_qubits}b")


# --------------------------------------------------------------------------
# QFT
# --------------------------------------------------------------------------
def qft_circuit(n):
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(math.pi / 2 ** (k - j), k, j)
    for j in range(n // 2):
        qc.swap(j, n - 1 - j)
    return qc


# --------------------------------------------------------------------------
# Quantum teleportation
# --------------------------------------------------------------------------
def teleportation_circuit(state="one"):
    """Teleport |state> from qubit 0 to qubit 2. No measurements (fidelity test).

    state: 'zero' | 'one' | 'plus' | 'custom' (uses Ry(pi/3)|0>)
    """
    qc = QuantumCircuit(3)
    if state == "one":
        qc.x(0)
    elif state == "plus":
        qc.h(0)
    elif state == "custom":
        qc.ry(math.pi / 3, 0)
    elif state != "zero":
        raise ValueError("unknown state")
    # Bell pair on (1, 2)
    qc.h(1)
    qc.cx(1, 2)
    # Alice's Bell-basis rotation
    qc.cx(0, 1)
    qc.h(0)
    # Bob's corrections
    qc.cx(1, 2)
    qc.cz(0, 2)
    return qc


def teleportation_fidelity(state="one"):
    """Fidelity of the teleported qubit vs the original single-qubit state."""
    from qiskit.quantum_info import DensityMatrix, partial_trace, state_fidelity

    qc = teleportation_circuit(state)
    rho = DensityMatrix(qc)
    bob = partial_trace(rho, [0, 1])  # keep qubit 2
    # reference single-qubit state
    ref_qc = QuantumCircuit(1)
    if state == "one":
        ref_qc.x(0)
    elif state == "plus":
        ref_qc.h(0)
    elif state == "custom":
        ref_qc.ry(math.pi / 3, 0)
    ref = Statevector(ref_qc)
    return float(state_fidelity(bob, ref))


# --------------------------------------------------------------------------
# Superdense coding
# --------------------------------------------------------------------------
def superdense_circuit(bits="10"):
    """Send 2 classical bits using 1 qubit + shared entanglement."""
    if len(bits) != 2 or any(c not in "01" for c in bits):
        raise ValueError("bits must be a 2-char binary string")
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    if bits[1] == "1":
        qc.z(0)
    if bits[0] == "1":
        qc.x(0)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


def superdense_expected_key(bits):
    # With the Z^b0 X^b1 encoding and CX(0,1)+H(0) decode, Bob recovers
    # exactly the sent bits: I->00, X->10, Z->01, ZX->11.
    return bits


# --------------------------------------------------------------------------
# VQE: H2 ground-state energy (2-qubit STO-3G, R = 0.735 A)
# --------------------------------------------------------------------------
H2_TERMS = [
    ("II", -1.052373245772859),
    ("IZ", 0.39793742484318045),   # Z0
    ("ZI", -0.39793742484318045),  # Z1
    ("ZZ", -0.01128010425623538),
    ("XX", 0.18093119978423156),
]


def h2_hamiltonian():
    return SparsePauliOp.from_list(H2_TERMS)


def h2_exact_energy():
    """Exact diagonalization (for honest comparison)."""
    H = h2_hamiltonian().to_matrix()
    return float(np.min(np.linalg.eigvalsh(H)))


def h2_ansatz(params):
    qc = QuantumCircuit(2)
    qc.ry(params[0], 0)
    qc.ry(params[1], 1)
    qc.cx(0, 1)
    qc.ry(params[2], 0)
    qc.ry(params[3], 1)
    return qc


def h2_expectation(params):
    H = h2_hamiltonian()
    psi = Statevector(h2_ansatz(params))
    return float(psi.expectation_value(H).real)


def vqe_h2(restarts=3, seed=7):
    """Run VQE for H2. Returns dict with energy, params, exact energy."""
    rng = np.random.default_rng(seed)
    best = (None, float("inf"))
    for _ in range(restarts):
        x0 = rng.uniform(-math.pi, math.pi, 4)
        x, f = nelder_mead(h2_expectation, x0)
        if f < best[1]:
            best = (x, f)
    exact = h2_exact_energy()
    return {
        "energy": best[1],
        "params": [float(p) for p in best[0]],
        "exact_energy": exact,
        "abs_error": abs(best[1] - exact),
    }


# --------------------------------------------------------------------------
# QAOA: MaxCut
# --------------------------------------------------------------------------
def maxcut_cost(edges):
    """Cost Hamiltonian as list of (pauli_label, coeff) for n qubits."""
    n = max(max(i, j) for i, j in edges) + 1
    terms = []
    for i, j in edges:
        label = ["I"] * n
        label[n - 1 - i] = "Z"
        label[n - 1 - j] = "Z"
        terms.append(("".join(label), 0.5))
    return n, terms  # H_C = sum 0.5*(I - Z_i Z_j); constant 0.5*|E| added later


def qaoa_maxcut_circuit(edges, gammas, betas):
    if np.isscalar(gammas):
        gammas, betas = [gammas], [betas]
    assert len(gammas) == len(betas)
    n, _ = maxcut_cost(edges)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        # e^{-i gamma H_C}: each ZZ term -> RZZ(gamma)
        for i, j in edges:
            qc.rzz(gamma, i, j)
        # mixer e^{-i beta X}: RX(2 beta)
        for i in range(n):
            qc.rx(2 * beta, i)
    qc.measure_all()
    return qc


def maxcut_bruteforce(edges):
    n = max(max(i, j) for i, j in edges) + 1
    best = -1
    for mask in range(2 ** n):
        cut = sum(1 for i, j in edges if ((mask >> i) & 1) != ((mask >> j) & 1))
        best = max(best, cut)
    return best


def qaoa_expected_cut(edges, gammas, betas):
    """Expected cut value from the statevector (no sampling noise)."""
    if np.isscalar(gammas):
        gammas, betas = [gammas], [betas]
    n, _ = maxcut_cost(edges)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        for i, j in edges:
            qc.rzz(gamma, i, j)
        for i in range(n):
            qc.rx(2 * beta, i)
    probs = Statevector(qc).probabilities_dict()
    exp_cut = 0.0
    for bitstr, pr in probs.items():
        # bitstr big-endian: char position from right = qubit index
        cut = sum(
            1 for i, j in edges
            if bitstr[n - 1 - i] != bitstr[n - 1 - j]
        )
        exp_cut += pr * cut
    return float(exp_cut)


def qaoa_maxcut(edges, p=2, restarts=6, seed=11):
    rng = np.random.default_rng(seed)

    def objective(v):
        return -qaoa_expected_cut(edges, v[:p], v[p:])

    # Deterministic coarse-grid seeding: p=2 landscapes are riddled with
    # local optima, so pure random restarts get stuck. Seed NM from the
    # best grid points, then add random restarts on top.
    starts = []
    if p == 2:
        grid_g = np.linspace(0.2, math.pi - 0.2, 6)
        grid_b = np.linspace(0.1, 1.5, 5)
        scored = []
        for g1 in grid_g:
            for b1 in grid_b:
                for g2 in grid_g:
                    for b2 in grid_b:
                        v = np.array([g1, b1, g2, b2])
                        scored.append((objective(v), v))
        scored.sort(key=lambda t: t[0])
        starts = [v for _, v in scored[:4]]
    starts += [rng.uniform(0, math.pi, 2 * p) for _ in range(restarts)]

    best = (None, float("inf"))
    for x0 in starts:
        x, f = nelder_mead(objective, x0, maxiter=400)
        if f < best[1]:
            best = (x, f)
    optimum = maxcut_bruteforce(edges)
    return {
        "expected_cut": -best[1],
        "optimum": optimum,
        "approx_ratio": -best[1] / optimum,
        "gammas": [float(v) for v in best[0][:p]],
        "betas": [float(v) for v in best[0][p:]],
        "p": p,
    }


# --------------------------------------------------------------------------
# Shor: N=15, a=2 demo ONLY (honest limits — see README)
# --------------------------------------------------------------------------
def shor_15_circuit():
    """Order-finding for N=15, a=2. 4 counting + 4 work qubits.

    2x mod 15 == left bit-rotation, so controlled-U^(2^j) are (controlled) swaps.
    """
    n_c, n_w = 4, 4
    qc = QuantumCircuit(n_c + n_w, n_c)
    count = list(range(n_c))
    work = list(range(n_c, n_c + n_w))  # work[0] = LSB
    qc.x(work[0])  # |0001>
    qc.h(count)
    # j=0: U^1 = rotate-left-by-1, controlled on count[0]
    for i in (2, 1, 0):
        qc.cswap(count[0], work[i], work[i + 1])
    # j=1: U^2 = rotate-left-by-2, controlled on count[1]
    qc.cswap(count[1], work[0], work[2])
    qc.cswap(count[1], work[1], work[3])
    # j=2,3: U^4 = U^8 = identity (order of 2 mod 15 is 4)
    qc.barrier()
    # inverse QFT on the counting register (composed inline — Aer cannot
    # execute opaque custom instructions, so no .to_instruction() here)
    iqft = qft_circuit(n_c).inverse()
    qc.compose(iqft, qubits=count, inplace=True)
    qc.measure(count, range(n_c))
    return qc


def _continued_fraction_convergents(num, den, max_den):
    conv = []
    a, b = num, den
    p0, p1, q0, q1 = 0, 1, 1, 0
    while b:
        q = a // b
        p0, p1 = p1, q * p1 + p0
        q0, q1 = q1, q * q1 + q0
        a, b = b, a - q * b
        if q1 <= max_den:
            conv.append((p1, q1))
    return conv


def shor_15_factors(counts, N=15, a=2):
    """Classical post-processing: continued fractions -> order -> factors."""
    found = set()
    for bitstr, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        s = int(bitstr, 2)
        if s == 0:
            continue
        for _, r in _continued_fraction_convergents(s, 16, N):
            if r <= 1 or r % 2 == 1:
                continue
            if pow(a, r, N) != 1:
                continue
            f1 = math.gcd(pow(a, r // 2) - 1, N)
            f2 = math.gcd(pow(a, r // 2) + 1, N)
            for f in (f1, f2):
                if 1 < f < N:
                    found.add(f)
    return sorted(found)
