"""Error mitigation for QuantumOS: readout-error mitigation and
zero-noise extrapolation (ZNE).

These are the two most widely used mitigation techniques (Qiskit Runtime
headline features), implemented for real:

1. Readout mitigation: build the confusion matrix M (M[m,s] = P(measure m |
   prepared s)) by preparing each basis state under readout noise, then
   invert it (least-squares, clipped, renormalized) on observed counts.
2. ZNE by unitary folding: scale noise by replacing each gate G with
   G (G^dagger G)^k (odd scale factors 1,3,5,...), measure the observable
   at each scale, and extrapolate to the zero-noise limit.

Both are verified by tests to actually recover ideal values on noisy sims.
"""

import logging

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

log = logging.getLogger("quantumos.mitigation")


# --------------------------------------------------------------------------
# readout-error mitigation
# --------------------------------------------------------------------------
def readout_calibration_matrix(n_qubits, noise_model, shots=4000, seed=7):
    """Build the 2^n x 2^n confusion matrix M with M[measured, prepared].

    Each basis state |s> is prepared and measured under the given noise
    model (which should contain readout errors). Returns (M, basis_states).
    """
    dim = 2 ** n_qubits
    M = np.zeros((dim, dim))
    sim = AerSimulator()
    for s in range(dim):
        qc = QuantumCircuit(n_qubits, n_qubits)
        for q in range(n_qubits):
            if (s >> q) & 1:
                qc.x(q)
        qc.measure(range(n_qubits), range(n_qubits))
        counts = sim.run(qc, shots=shots, noise_model=noise_model,
                         seed_simulator=seed + s).result().get_counts()
        for key, c in counts.items():
            m = int(key, 2)  # big-endian key; consistent index use below
            M[m, s] = c / shots
    # normalize columns (guard against shot noise drift)
    M = M / M.sum(axis=0, keepdims=True)
    return M


def mitigate_counts(counts, M, n_qubits):
    """Apply M^{-1} to observed counts via least squares.

    Returns mitigated counts dict (non-negative, renormalized to the
    original total). M must use the same bit-endian convention as
    readout_calibration_matrix.
    """
    dim = 2 ** n_qubits
    total = sum(counts.values())
    y = np.zeros(dim)
    for key, c in counts.items():
        y[int(key, 2)] += c
    x, *_ = np.linalg.lstsq(M, y, rcond=None)
    x = np.clip(x, 0, None)
    if x.sum() > 0:
        x = x * total / x.sum()
    out = {}
    for i, v in enumerate(x):
        if v > 0.5:  # ignore numerical dust
            out[format(i, f"0{n_qubits}b")] = float(v)
    return out


# --------------------------------------------------------------------------
# zero-noise extrapolation by unitary folding
# --------------------------------------------------------------------------
def fold_circuit(circuit, scale):
    """Return circuit with noise scaled by `scale` (odd integer >= 1).

    Each unitary gate G becomes G (G^dagger G)^((scale-1)/2), i.e. the
    logical operation is unchanged but physical noise scales ~linearly.
    Measurements and barriers pass through unfolded.
    """
    if scale < 1 or scale % 2 == 0:
        raise ValueError("scale must be a positive odd integer")
    out = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    reps = (scale - 1) // 2
    for inst in circuit.data:
        name = inst.operation.name
        if name in ("measure", "barrier", "reset"):
            out.append(inst.operation, inst.qubits, inst.clbits)
            continue
        try:
            inv = inst.operation.inverse()
        except Exception:
            # non-invertible op: cannot fold, keep as-is (documented)
            out.append(inst.operation, inst.qubits, inst.clbits)
            continue
        for _ in range(reps):
            out.append(inst.operation, inst.qubits, inst.clbits)
            out.append(inv, inst.qubits, inst.clbits)
        out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def zne_extrapolate(circuit, expect_fn, noise_model, scales=(1, 3, 5),
                    shots=2000, seed=7):
    """Zero-noise-extrapolate an observable.

    circuit: WITHOUT measurements (they are added after folding).
    expect_fn(counts) -> float: the observable estimator.
    Returns dict with per-scale values, linear fit, and the zero-noise
    extrapolated value.
    """
    sim = AerSimulator()
    nq, nc = circuit.num_qubits, circuit.num_qubits
    values = []
    for s in scales:
        folded = fold_circuit(circuit, s)
        meas = QuantumCircuit(nq, nc)
        meas.compose(folded, inplace=True)
        meas.measure(range(nq), range(nc))
        counts = sim.run(meas, shots=shots, noise_model=noise_model,
                         seed_simulator=seed).result().get_counts()
        values.append(expect_fn(counts))
    # linear fit value = a * scale + b ; extrapolate to scale 0
    x = np.array(scales, dtype=float)
    y = np.array(values, dtype=float)
    A = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return {
        "scales": list(scales),
        "values": [float(v) for v in values],
        "slope": float(a),
        "zero_noise_value": float(b),
    }


def zz_expectation(counts):
    """<Z x Z> estimator from 2-qubit counts (for Bell/GHZ tests)."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    even = sum(c for k, c in counts.items() if k in ("00", "11"))
    return (2 * even - total) / total
