# QuantumOS (→ VQOS) — Gap Analysis vs Production Quantum Platforms

**Date:** 2026-10-04 · **Author:** Nerc (gap-fill build)
**Reference platforms surveyed:** Qiskit algorithms library + transpile + primitives
(Sampler/Estimator), Qiskit Runtime (sessions, hybrid loops), AWS Braket,
Azure Quantum, D-Wave Ocean, PennyLane.

**Current QuantumOS baseline (pre-gap-fill):**
Algorithms (9): Deutsch-Jozsa, Bernstein-Vazirani, Grover, QFT, teleportation,
superdense coding, VQE (H₂), QAOA (MaxCut), toy Shor (N=15/21/33) + Crypto Lab
(Grover PIN, toy-hash preimage, security table). Systems: priority scheduler,
qubit register manager, session manager, QASM/JSON circuit filesystem, resource
monitor, IBM Quantum backend (honest simulator fallback), CLI, Flask web UI,
5 validated scenarios.

---

## Bucket 1 — ALGORITHMS / LOGIC (missing)

| # | Gap | Why it matters (platform baseline) |
|---|-----|-------------------------------------|
| A1 | **Simon's algorithm** | Canonical exponential-speedup oracle algorithm; Qiskit textbook set |
| A2 | **Standalone Quantum Phase Estimation** | Core subroutine of Shor/HHL; only exists buried inside Shor demos |
| A3 | **Quantum counting** | QPE-on-Grover; the standard "how many solutions" primitive |
| A4 | **Amplitude estimation** | Finance/MC use-case primitive (PennyLane/Qiskit Finance staple) |
| A5 | **Repetition-code error correction demo** | Every platform teaches QEC via bit/phase-flip codes first |
| A6 | **HHL (small, honest)** | The flagship "quantum linear algebra" algorithm; always demoed 2×2 |
| A7 | **Discrete quantum walk** | Basis of many quantum algorithms; missing entirely |
| A8 | Iterative/adaptive QPE, amplitude amplification generalizations | Left out — need deeper circuits; honest omission |

## Bucket 2 — SYSTEMS (missing)

| # | Gap | Why it matters |
|---|-----|----------------|
| S1 | **Realistic noise models** (T1/T2 thermal relaxation + readout + depolarizing, device-parameterized) | Braket/Azure/Qiskit all ship device-calibrated noise; we had only toy depolarizing |
| S2 | **Density-matrix simulation path** | Required for correct noisy simulation; statevector+noise is approximate |
| S3 | **Device profile** (qubit count, coupling map, per-qubit T1/T2, gate/readout errors — fake-backend style) | Qiskit's fake backends are the standard dev target |
| S4 | **Transpiler passes** (basis decomposition, inverse cancellation, 1q merging, layout+routing on coupling map, before/after report) | `transpile()` is the single most-used Qiskit call; we had none |
| S5 | **Error mitigation** (readout calibration-matrix mitigation, zero-noise extrapolation by unitary folding) | Qiskit Runtime's headline feature; missing entirely |
| S6 | **Benchmarks** (quantum volume, randomized benchmarking → error per Clifford) | How the industry compares devices; we reported no device metrics |
| S7 | **Hybrid runtime sessions** (classical optimizer loop with per-iteration quantum evaluations + persisted history, Qiskit-Runtime-style) | VQE/QAOA currently run as one-shot scripts, not sessions |
| S8 | **Persistent job history** (SQLite: every job with circuit, provenance, timestamps, result; CLI query) | Real platforms keep job records; ours vanished on exit |
| S9 | **Annealing backend interface** (D-Wave Ocean QUBO/BQM path, honest "needs token" when unconfigured) | D-Wave is half the quantum-hardware world; we had no annealing story |

## Bucket 3 — FEATURES (missing)

| # | Gap | Why it matters |
|---|-----|----------------|
| F1 | **Circuit visualization** (text diagram, matplotlib plot) | Every platform renders circuits |
| F2 | **Bloch sphere** for single-qubit states | Standard teaching/debugging visual |
| F3 | **Measurement histograms** | The default result view everywhere |
| F4 | Web UI plots (per-job visualizations) | Our web UI was tables-only |
| F5 | Pulse-level control | **Deliberately omitted** — needs real QPU; no honest simulated version exists at our scale |
| F6 | Multi-programming / circuit batching | Omitted — marginal value on a simulator; scheduler covers the need |
| F7 | Distributed / circuit-knitting | Omitted — research-grade, needs real multi-QPU |

---

## Build decision

Implement **A1–A7, S1–S9, F1–F4** — all genuinely implementable in simulation
with honest limits noted. Deliberately omit **A8, F5–F7** (need real hardware
or research-grade infrastructure; faking them would violate the no-mocks rule).
