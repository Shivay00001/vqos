# QuantumOS ⚛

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
| Noise model | Toy depolarizing model, NOT a real device's noise. The noise-impact scenario shows the *direction* of the gap, not its size on hardware. |
| "Quantum advantage" | None claimed. Everything here runs faster classically at these sizes — this OS is for learning, prototyping, and honest benchmarking. |

## Layout

```
quantumos/          the OS package
  kernel.py         Aer execution engine
  scheduler.py      job queue
  qubits.py         register manager
  sessions.py       multi-program sessions
  qfs.py            circuit filesystem
  resources.py      circuit analysis
  algorithms.py     9 algorithms
  scenarios.py      5 real-world scenarios
  analysis.py       histograms, plots, noise reports
  hardware.py       IBM Quantum backend (optional)
  server.py         web UI
  system.py         QuantumOS facade
qos.py              CLI
tests/              36 tests
```

## License

Apache-2.0. Built on Qiskit (Apache-2.0).
