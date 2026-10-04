"""Analysis & patterns: histograms, success metrics, noise reports, plots."""

import logging
import os

log = logging.getLogger("quantumos.analysis")


def success_probability(counts, target_keys):
    """Fraction of shots landing on any of the target bit-strings."""
    if isinstance(target_keys, str):
        target_keys = {target_keys}
    else:
        target_keys = set(target_keys)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(c for k, c in counts.items() if k in target_keys) / total


def top_k(counts, k=5):
    return sorted(counts.items(), key=lambda kv: -kv[1])[:k]


def dominant_pattern(counts):
    """The most frequent outcome and its share — the 'pattern' detector."""
    if not counts:
        return None, 0.0
    total = sum(counts.values())
    key = max(counts, key=counts.get)
    return key, counts[key] / total


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_histogram(counts, path, title="Measurement outcomes"):
    plt = _mpl()
    keys = sorted(counts)
    vals = [counts[k] for k in keys]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(keys, vals)
    ax.set_title(title)
    ax.set_xlabel("bit-string")
    ax.set_ylabel("counts")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log.info("histogram -> %s", path)
    return path


def plot_circuit(circuit, path):
    plt = _mpl()
    fig = circuit.draw(output="mpl")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("circuit diagram -> %s", path)
    return path


def plot_bloch(statevector, path):
    """Bloch sphere for single-qubit statevectors."""
    from qiskit.visualization import plot_bloch_vector
    from qiskit.quantum_info import DensityMatrix, partial_trace

    plt = _mpl()
    if statevector.num_qubits != 1:
        rho = partial_trace(DensityMatrix(statevector), list(range(1, statevector.num_qubits)))
    else:
        rho = statevector
    bloch = [
        float((rho.to_operator().data @ _pauli(s)).trace().real) for s in ("X", "Y", "Z")
    ]
    fig = plot_bloch_vector(bloch)
    fig.savefig(path)
    plt.close(fig)
    log.info("bloch sphere -> %s", path)
    return path


def _pauli(name):
    import numpy as np

    return {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.array([[1, 0], [0, -1]])}[name]


def noise_report(clean_counts, noisy_counts):
    """Honest comparison dict between ideal and noisy runs."""
    key, share = dominant_pattern(clean_counts)
    nkey, nshare = dominant_pattern(noisy_counts)
    return {
        "clean_dominant": key,
        "clean_dominant_share": round(share, 4),
        "noisy_dominant": nkey,
        "noisy_dominant_share": round(nshare, 4),
        "answer_changed": key != nkey,
        "verdict": (
            "NOISE FLIPPED THE ANSWER — do not trust this circuit on real hardware "
            "without error mitigation."
            if key != nkey
            else "Dominant answer survived noise, but margins shrank — verify on hardware."
        ),
    }
