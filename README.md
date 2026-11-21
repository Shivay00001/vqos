# VQOS ⚛ (formerly QuantumOS)

Built by [VisionQuantech](https://visionquantech.com) — AI agents, apps & tools for small businesses.

> **Note:** this project was renamed from `quantumos` to **VQOS** (VisionQuantech
> Quantum Operating System). The package is still imported as `quantumos`;
> only the repo/project name changed.

A quantum computer operating system by **VisionQuantech Lab** — local quantum
simulation today, real quantum hardware when you're ready.

## What it is

QuantumOS treats quantum programs like an OS treats processes:

| OS concept | QuantumOS |
|---|---|
| Kernel | `QuantumKernel` — Qiskit Aer simulator (statevector/qasm) |
| Process queue | `JobScheduler` — priorities, QUEUED/RUNNING/DONE/FAILED/CANCELLED |
| Memory manager | `QubitManager` — isolated qubit registers per session |
| Users/sessions | `SessionManager` — separate contexts, auto-cleanup |
| Filesystem | `qfs` — save/load circuits as QASM + JSON (stored in `["u3","cx"]` basis so QASM round-trips byte-exact; unitary-equivalent to the original) |
| System monitor | `resources.analyze_circuit` — depth, gate counts, width |
| Device drivers | `hardware.IBMQuantumBackend` — real QPUs via IBM Quantum free tier |

**Algorithm library:** Deutsch-Jozsa, Bernstein-Vazirani, Grover search, QFT,
quantum teleportation, superdense coding, VQE (H₂), QAOA (MaxCut), Shor (N=15).

**Scenario engine:** real-world scenarios (warehouse search, H₂ energy,
delivery-zone partition, teleportation, noise impact) mapped to algorithms,
each with stated assumptions and an honest interpretation of results.

**Interfaces:** CLI (`qos.py`), Python API, web UI (Flask).

## Quick start

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python qos.py status
python qos.py run-algo grover --shots 1024
python qos.py scenario all          # 5 acceptance scenarios
python qos.py serve --port 5057     # web UI
```

Python API:

```python
from quantumos import QuantumOS, algorithms as A

qos = QuantumOS()
job = qos.scheduler.submit(A.grover_circuit(4, 5), name="search", shots=1024)
qos.scheduler.drain()
print(qos.scheduler.get(job).result["counts"])
```

Real hardware (optional, free):

```bash
# 1. Get a free token at https://quantum.ibm.com
# 2. Store it (file mode 600, never printed or logged):
python qos.py hardware save-token <TOKEN>
python qos.py hardware backends
```

## Tests

```bash
python tests/test_algorithms.py   # 15 tests: every algorithm vs expected outcome
python tests/test_os.py           # 23 tests: scheduler, qubits, sessions, qfs, scenarios
python tests/test_crypto.py       # 12 tests: Shor 15/21/33, Grover PIN + toy-hash preimage, security table
python -m pytest tests/           # 50 tests: everything above + tests/test_audit.py
                                  # (priority queue-jumping, session isolation, exact QASM
                                  # roundtrip, backend provenance, web 400s, hw honesty)
```

All tests pass on the reference machine (2 CPU, 7 GB RAM).

Every result carries backend provenance (`"backend": "simulator"` /
`"real_hardware": false`); nothing is ever presented as QPU output unless
it really ran on a QPU. Without an IBM token, IBM-backend jobs are refused
at submit time — never queued, never faked.

## Cryptanalysis Lab (educational)

```bash
python qos.py crypto-demo shor --n 21     # Shor factoring demo (N = 15, 21, 33)
python qos.py crypto-demo pin --pin 1234  # Grover 4-digit PIN search (~101 vs ~8192 queries)
python qos.py crypto-demo hash            # classical vs quantum security-bits table
```

Or open the web UI (`python qos.py serve`) → **Cryptanalysis Lab**.

**Safety rule — read this:** this lab is toy-scale education ONLY. It factors
tiny numbers, finds 4-digit PINs, and searches 8-bit toy hashes on a local
simulator. It is NOT a password cracker and NOT a hacking tool: no code path
accepts a real hash, real password, or real key size, and no guide for attacking
real systems is included. Real RSA-2048 needs millions of error-corrected
qubits; real bcrypt/SHA-256 are untouched by Grover at any feasible scale.
Quantum-safe crypto already exists: NIST ML-KEM (Kyber), ML-DSA (Dilithium),
SLH-DSA (SPHINCS+).

## Honest limits

| Area | Limit |
|---|---|
| Local simulator | Statevector memory doubles per qubit; this machine is comfortable to ~20 qubits, hard cap 25. Beyond that you need a bigger machine or real hardware. |
| Real QPU | Requires YOUR free IBM Quantum token; free-tier jobs wait in IBM's fair-share queue (minutes–hours). QuantumOS does not include any token. |
| Shor | Demos for N=15, 21, 33 (up to 18 qubits, generic order-finding). Factoring anything real needs millions of error-corrected qubits — no laptop or current QPU does it. |
| Grover | Quadratic speedup is real but the oracle (the "sensor") is assumed given — building oracles is the hard part in practice. |
| VQE H₂ | Minimal STO-3G basis, fixed bond length; reports electronic energy (-1.857 Ha). Real chemistry needs larger basis sets and error mitigation. |
| QAOA | Heuristic. p=1 provably caps at ~70% on our 6-node graph (verified by grid search); p=2 reaches ~88%. Classical brute force wins at this size. |
| Noise model | Realistic device noise available: T1/T2 thermal relaxation + depolarizing + readout error from a 5-qubit device profile (`quantumos/noise.py`), with a density-matrix simulation path. The old toy depolarizing model remains for quick demos. |
| "Quantum advantage" | None claimed. Everything here runs faster classically at these sizes — this OS is for learning, prototyping, and honest benchmarking. |
| D-Wave annealing | Interface ready (`quantumos/annealing.py`: QUBO/BQM submit path). Refuses loudly without an API token — free path is the D-Wave Quantum LaunchPad program. QUBO builders + exact classical verifier included. |
| Pulse control | Not implemented — needs real QPU hardware; no honest simulated version at this scale. |

## New in v1.1 (gap-fill)

**Algorithms** (`quantumos/advanced_algorithms.py`): Simon's, standalone QPE,
quantum counting, amplitude estimation, 3-qubit repetition-code QEC demo
(exact logical-vs-physical error rates), HHL 2×2 (fidelity 1.0 verified),
discrete quantum walk (ballistic spread verified vs classical).

**Systems**: realistic noise models + 5-qubit device profile + density-matrix
path (`noise.py`); transpiler passes — basis decomposition, inverse
cancellation, 1q merging, coupling-map layout/routing with before/after
report (`transpile.py`); readout-error mitigation + zero-noise extrapolation
(`mitigation.py`); quantum volume + randomized benchmarking (`benchmarks.py`);
hybrid variational sessions with persisted history (`runtime.py`); SQLite
job history (`qos.py jobs list/show`); D-Wave annealing interface
(`annealing.py`).

**Features**: circuit diagrams (text + PNG), Bloch sphere, measurement
histograms (`viz.py`); web UI `/visualize` page and per-job
`/jobs/<id>/{histogram,diagram}.png`.

```
qos.py benchmark qv --n 3      # quantum volume (ideal + noisy)
qos.py benchmark rb            # randomized benchmarking -> EPC
qos.py transpile-demo          # transpiler stage-by-stage report
qos.py mitigate-demo           # readout mitigation + ZNE demos
qos.py jobs list               # persistent job history
qos.py anneal status           # D-Wave backend status
```

## Layout

```
quantumos/          the OS package
  kernel.py         Aer execution engine
  scheduler.py      job queue (records to SQLite history)
  qubits.py         register manager
  sessions.py       multi-program sessions
  qfs.py            circuit filesystem
  resources.py      circuit analysis
  algorithms.py     9 algorithms
  advanced_algorithms.py  Simon, QPE, counting, AE, QEC, HHL, quantum walk
  noise.py          realistic noise models + device profile + density matrix
  transpile.py      basis/inverse-cancel/1q-merge/layout-route passes
  mitigation.py     readout mitigation + zero-noise extrapolation
  benchmarks.py     quantum volume + randomized benchmarking
  runtime.py        hybrid variational sessions
  jobs_db.py        SQLite job history
  viz.py            circuit diagrams, Bloch sphere, histograms
  annealing.py      D-Wave Ocean interface (honest, needs token)
  scenarios.py      5 real-world scenarios
  analysis.py       histograms, plots, noise reports
  hardware.py       IBM Quantum backend (optional)
  server.py         web UI (+ /visualize, per-job PNGs)
  system.py         QuantumOS facade
qos.py              CLI
tests/              82 tests
```

## License

Apache-2.0. Built on Qiskit (Apache-2.0).