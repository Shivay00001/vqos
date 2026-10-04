"""Device benchmarks for QuantumOS: quantum volume and randomized
benchmarking. These are the industry-standard metrics (IBM, AWS) for
comparing quantum devices — implemented honestly at small scale.

- Quantum volume: random model circuits (n qubits, depth n); a device
  "achieves" QV 2^n when mean heavy-output probability > 2/3.
- Randomized benchmarking: random 1-qubit Clifford sequences + inverse;
  exponential fit of survival probability -> error per Clifford (EPC).
"""

import logging
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Operator, random_clifford, random_unitary

log = logging.getLogger("quantumos.benchmarks")


# --------------------------------------------------------------------------
# quantum volume (small n, honest)
# --------------------------------------------------------------------------
def qv_model_circuit(n, seed):
    """One QV model circuit: n qubits, n layers of random pairing + random SU(4)."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(n):
        perm = rng.permutation(n)
        for a, b in zip(perm[0::2], perm[1::2]):
            U = random_unitary(4, seed=int(rng.integers(2 ** 31))).data
            # embed SU(4) on (a,b): build via Operator to keep qubit order sane
            op = Operator(U)
            qc.unitary(op, [a, b])
    qc.measure(range(n), range(n))
    return qc


def qv_heavy_probability(circuit, ideal_probs):
    """Heavy outputs = bitstrings with ideal prob > median. Returns the
    ideal heavy set (for later noisy evaluation)."""
    probs = np.array(ideal_probs)
    median = np.median(probs)
    heavy = {i for i, p in enumerate(probs) if p > median}
    return heavy


def quantum_volume_run(n, noise_model=None, trials=12, shots=1000, seed=11):
    """Run the QV protocol for n qubits.

    For each trial: ideal heavy set from statevector; noisy (or ideal)
    execution; heavy-output probability h. Returns mean h and whether the
    2/3 threshold is cleared (the honest small-n QV verdict).
    """
    from qiskit.quantum_info import Statevector

    sim = AerSimulator()
    heavy_probs = []
    for t in range(trials):
        qc = qv_model_circuit(n, seed + t)
        sv = Statevector.from_instruction(
            qc.remove_final_measurements(inplace=False))
        ideal = np.abs(sv.data) ** 2
        heavy = qv_heavy_probability(qc, ideal)
        counts = sim.run(qc, shots=shots, noise_model=noise_model,
                         seed_simulator=seed + 1000 + t).result().get_counts()
        total = sum(counts.values())
        h = sum(c for k, c in counts.items() if int(k, 2) in heavy) / total
        heavy_probs.append(h)
    mean_h = float(np.mean(heavy_probs))
    return {
        "n": n,
        "trials": trials,
        "mean_heavy_prob": mean_h,
        "std_heavy_prob": float(np.std(heavy_probs)),
        "threshold": 2 / 3,
        "passes": bool(mean_h > 2 / 3),
        "quantum_volume": 2 ** n if mean_h > 2 / 3 else None,
    }


# --------------------------------------------------------------------------
# randomized benchmarking (1 qubit -> error per Clifford)
# --------------------------------------------------------------------------
def rb_sequence_circuit(m, seed):
    """m random 1q Cliffords followed by the global inverse; ends in |0>.

    Cliffords are inlined (compose) so the circuit contains only basis
    gates that Aer can execute.
    """
    cliff = random_clifford(1, seed=seed)
    qc = QuantumCircuit(1, 1)
    qc.compose(cliff.to_circuit(), [0], inplace=True)
    acc = cliff
    for i in range(1, m):
        c = random_clifford(1, seed=seed + i)
        qc.compose(c.to_circuit(), [0], inplace=True)
        # NB: Clifford.compose follows circuit order: acc.compose(c)
        # means "acc then c" (opposite of matrix-multiplication order).
        acc = acc.compose(c)
    inv = acc.adjoint()
    qc.compose(inv.to_circuit(), [0], inplace=True)
    qc.measure(0, 0)
    return qc


def rb_1q(lengths=(1, 10, 20, 40, 80), seqs_per_length=16, shots=500,
          noise_model=None, seed=21):
    """1-qubit Clifford RB. Fits survival(m) = A * p^m + B.

    Returns p, EPC = (1-p)/2, and the raw survival curve. With no noise,
    EPC ~ 0; with depolarizing noise it tracks the physical error rate.
    """
    from scipy.optimize import curve_fit

    sim = AerSimulator()
    lengths = list(lengths)
    surv = []
    for m in lengths:
        vals = []
        for s in range(seqs_per_length):
            qc = rb_sequence_circuit(m, seed + 7919 * m + s)
            counts = sim.run(qc, shots=shots, noise_model=noise_model,
                             seed_simulator=seed + s).result().get_counts()
            vals.append(counts.get("0", 0) / shots)
        surv.append(float(np.mean(vals)))

    def model(m, A, p, B):
        return A * p ** m + B

    try:
        (A, p, B), _ = curve_fit(
            model, np.array(lengths, dtype=float), np.array(surv),
            p0=[0.5, 0.99, 0.5], bounds=([0, 0.9, 0], [1, 1.0, 1]),
            maxfev=10000)
    except RuntimeError:
        A, p, B = 0.5, 1.0, 0.5
    epc = (1 - float(p)) / 2  # d=2: r = (1-p)(1-1/d)
    return {
        "lengths": lengths,
        "survival": surv,
        "fit_A": float(A),
        "fit_p": float(p),
        "fit_B": float(B),
        "epc": float(epc),
    }
