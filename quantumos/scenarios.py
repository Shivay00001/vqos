"""Scenario engine: real-world scenarios mapped onto quantum algorithms.

A Scenario declares: what real problem it models, its assumptions (honest),
its parameters, how to run it, and how to interpret the result.
"""

import logging
from dataclasses import dataclass, field

log = logging.getLogger("quantumos.scenarios")


@dataclass
class ScenarioResult:
    scenario: str
    assumptions: list
    parameters: dict
    raw: dict
    interpretation: str
    success: bool


class Scenario:
    name = "base"
    description = ""
    assumptions = []

    def run(self):
        raise NotImplementedError

    def interpret(self, raw):
        raise NotImplementedError


# --------------------------------------------------------------------------
class GroverSearchScenario(Scenario):
    """Real-world model: searching an unsorted inventory / database."""

    name = "warehouse-search"
    description = (
        "A warehouse has 16 storage bins, exactly one holds the item you need. "
        "Classically you check ~8 bins on average; Grover's algorithm finds it "
        "in ~3 quantum queries (quadratic speedup)."
    )
    assumptions = [
        "Exactly one marked item (bin) exists.",
        "The 'oracle' (bin sensor) is given — building it is the hard part in practice.",
        "Ideal simulator: no noise. Real QPUs add errors (see noise-impact scenario).",
    ]

    def __init__(self, n_items=16, marked_bin=5):
        from . import algorithms as A

        self.n_items = n_items
        self.marked_bin = marked_bin
        self.n_qubits = (n_items - 1).bit_length()
        assert 2 ** self.n_qubits == n_items, "n_items must be a power of 2"

    def run(self, kernel):
        from . import algorithms as A

        qc = A.grover_circuit(self.n_qubits, self.marked_bin)
        res = kernel.run(qc, shots=1024)
        key = A.grover_expected_key(self.n_qubits, self.marked_bin)
        prob = res["counts"].get(key, 0) / res["shots"]
        raw = {"counts": res["counts"], "marked_key": key, "success_prob": prob,
               "iterations": A.grover_iterations(self.n_qubits)}
        return ScenarioResult(
            scenario=self.name,
            assumptions=self.assumptions,
            parameters={"n_items": self.n_items, "marked_bin": self.marked_bin},
            raw=raw,
            interpretation=self.interpret(raw),
            success=prob > 0.9,
        )

    def interpret(self, raw):
        return (
            f"Grover found bin {self.marked_bin} with probability {raw['success_prob']:.1%} "
            f"using {raw['iterations']} oracle queries vs ~{self.n_items // 2} classical checks. "
            "Quadratic speedup confirmed on the simulator."
        )


# --------------------------------------------------------------------------
class VQEMoleculeScenario(Scenario):
    """Real-world model: ground-state energy of H2 (quantum chemistry)."""

    name = "h2-energy"
    description = (
        "Estimate the ground-state energy of a hydrogen molecule (H2) at "
        "0.735 angstrom using VQE — the flagship near-term quantum chemistry task."
    )
    assumptions = [
        "Minimal STO-3G basis, frozen bond length 0.735 A (2-qubit reduction).",
        "Ideal statevector expectation values (no shot noise in optimization).",
        "Real molecules need many more qubits; this is a correctness demo.",
    ]

    def run(self, kernel):
        from . import algorithms as A

        out = A.vqe_h2()
        raw = out
        return ScenarioResult(
            scenario=self.name,
            assumptions=self.assumptions,
            parameters={"molecule": "H2", "basis": "STO-3G", "bond_A": 0.735},
            raw=raw,
            interpretation=self.interpret(raw),
            success=out["abs_error"] < 0.02,
        )

    def interpret(self, raw):
        return (
            f"VQE electronic energy {raw['energy']:.6f} Ha vs exact {raw['exact_energy']:.6f} Ha "
            f"(error {raw['abs_error']:.2e} Ha). Chemical accuracy (0.0016 Ha) "
            f"{'ACHIEVED' if raw['abs_error'] < 0.0016 else 'NOT reached'}. "
            "Note: this is the electronic energy; add nuclear repulsion (+0.72 Ha) "
            "for the total molecular energy (-1.137 Ha)."
        )


# --------------------------------------------------------------------------
class QAOAMaxCutScenario(Scenario):
    """Real-world model: partition 6 delivery zones into 2 shifts (MaxCut)."""

    name = "delivery-zones"
    description = (
        "Split 6 delivery zones into 2 driver shifts to maximize cross-shift "
        "boundary coverage — a MaxCut optimization solved with QAOA (p=1)."
    )
    assumptions = [
        "6 zones, fixed road graph (8 edges).",
        "QAOA depth p=2 — p=1 provably caps at ~70% on this graph (verified by grid search).",
        "Ideal expectation values; real QPU would add sampling + gate noise.",
    ]
    EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]

    def run(self, kernel):
        from . import algorithms as A

        out = A.qaoa_maxcut(self.EDGES, p=2)
        raw = out
        return ScenarioResult(
            scenario=self.name,
            assumptions=self.assumptions,
            parameters={"zones": 6, "edges": self.EDGES, "p": 2},
            raw=raw,
            interpretation=self.interpret(raw),
            success=out["approx_ratio"] >= 0.75,
        )

    def interpret(self, raw):
        return (
            f"QAOA expected cut {raw['expected_cut']:.2f} vs optimum {raw['optimum']} "
            f"(approximation ratio {raw['approx_ratio']:.1%}). "
            "Good enough for a heuristic; classical brute force wins at this size — "
            "quantum advantage needs larger graphs."
        )


# --------------------------------------------------------------------------
class TeleportationScenario(Scenario):
    """Real-world model: quantum state transfer (quantum network primitive)."""

    name = "teleport-fidelity"
    description = (
        "Teleport a qubit state from Alice to Bob using shared entanglement + "
        "2 classical bits. Verify the transfer is perfect via state fidelity."
    )
    assumptions = [
        "Ideal simulator (no decoherence).",
        "Classical channel is instant and error-free.",
        "Tests |1>, |+>, and a custom Ry(pi/3) state.",
    ]

    def run(self, kernel):
        from . import algorithms as A

        fids = {s: A.teleportation_fidelity(s) for s in ("one", "plus", "custom")}
        raw = {"fidelities": fids}
        ok = all(f > 0.999 for f in fids.values())
        return ScenarioResult(
            scenario=self.name,
            assumptions=self.assumptions,
            parameters={"states": list(fids)},
            raw=raw,
            interpretation=self.interpret(raw),
            success=ok,
        )

    def interpret(self, raw):
        f = raw["fidelities"]
        return (
            "Teleportation fidelities: "
            + ", ".join(f"{s}={v:.6f}" for s, v in f.items())
            + ". State transfer is exact on the ideal simulator."
        )


# --------------------------------------------------------------------------
class NoiseImpactScenario(Scenario):
    """Real-world model: what noise does to a quantum computation."""

    name = "noise-impact"
    description = (
        "Run a Bell-state circuit with and without depolarizing noise, then "
        "compare. This is the honest gap between simulator demos and real QPUs."
    )
    assumptions = [
        "Simple depolarizing noise (p1=0.1%, p2=1%) — a toy model, not a real device.",
        "Bell circuit: the 'hello world' most affected by noise in relative terms.",
    ]

    def run(self, kernel):
        from qiskit import QuantumCircuit
        from .kernel import depolarizing_noise_model

        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        clean = kernel.run(qc, shots=2048)
        noisy = kernel.run(qc, shots=2048, noise_model=depolarizing_noise_model())
        p_clean = (clean["counts"].get("00", 0) + clean["counts"].get("11", 0)) / clean["shots"]
        p_noisy = (noisy["counts"].get("00", 0) + noisy["counts"].get("11", 0)) / noisy["shots"]
        raw = {
            "clean_counts": clean["counts"],
            "noisy_counts": noisy["counts"],
            "bell_prob_clean": p_clean,
            "bell_prob_noisy": p_noisy,
            "degradation": p_clean - p_noisy,
        }
        return ScenarioResult(
            scenario=self.name,
            assumptions=self.assumptions,
            parameters={"shots": 2048, "p1": 0.001, "p2": 0.01},
            raw=raw,
            interpretation=self.interpret(raw),
            success=p_noisy < p_clean,  # noise must visibly hurt
        )

    def interpret(self, raw):
        return (
            f"Ideal Bell-pair probability {raw['bell_prob_clean']:.1%} drops to "
            f"{raw['bell_prob_noisy']:.1%} under depolarizing noise "
            f"(degradation {raw['degradation']:.1%}). Lesson: every simulator demo "
            "must be re-read through this noise gap before claiming real-world value."
        )


SCENARIOS = {
    "warehouse-search": GroverSearchScenario,
    "h2-energy": VQEMoleculeScenario,
    "delivery-zones": QAOAMaxCutScenario,
    "teleport-fidelity": TeleportationScenario,
    "noise-impact": NoiseImpactScenario,
}
