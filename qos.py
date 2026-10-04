#!/usr/bin/env python3
"""qos — the QuantumOS command line.

Examples:
  python qos.py status
  python qos.py run-algo grover --shots 1024
  python qos.py scenario warehouse-search
  python qos.py scenario all
  python qos.py serve --port 5057
  python qos.py hardware save-token <TOKEN>
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantumos import QuantumOS, JobStatus  # noqa: E402
from quantumos import algorithms as A  # noqa: E402
from quantumos import advanced_algorithms as AA  # noqa: E402
from quantumos import analysis as az  # noqa: E402
from quantumos import cryptanalysis as CX  # noqa: E402
from quantumos import transpile as TP  # noqa: E402
from quantumos import mitigation as MT  # noqa: E402
from quantumos import benchmarks as BM  # noqa: E402
from quantumos import noise as NZ  # noqa: E402
from quantumos import annealing as AN  # noqa: E402
from quantumos.jobs_db import format_record  # noqa: E402
from quantumos.resources import analyze_circuit, format_report  # noqa: E402
from quantumos.scenarios import SCENARIOS  # noqa: E402


def _boot(args):
    return QuantumOS(max_qubits=args.qubits, default_shots=args.shots)


def _qpe_t_demo():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import TGate
    prep = QuantumCircuit(1)
    prep.x(0)  # |1> is the eigenstate of T
    return AA.qpe_circuit(TGate().to_matrix(), 3, prep)


ALGOS = {
    "grover": lambda: A.grover_circuit(4, 5),
    "deutsch_jozsa": lambda: A.deutsch_jozsa_circuit(3, "balanced"),
    "bernstein_vazirani": lambda: A.bernstein_vazirani_circuit("1011"),
    "qft_demo": lambda: A.qft_circuit(3),
    "teleport": lambda: A.teleportation_circuit("one"),
    "superdense": lambda: A.superdense_circuit("10"),
    "shor15": lambda: A.shor_15_circuit(),
    "simon": lambda: AA.simon_circuit("101"),
    "qpe": _qpe_t_demo,
    "quantum_counting": lambda: AA.quantum_counting_circuit(3, 5, 5),
    "walk": lambda: AA.quantum_walk_circuit(16, 6),
    "hhl": lambda: AA.hhl_2x2_circuit(),
}


def cmd_status(args):
    qos = _boot(args)
    print(json.dumps(qos.status(), indent=2, default=str))


def cmd_run_algo(args):
    qos = _boot(args)
    builder = ALGOS.get(args.algo)
    if not builder:
        print(f"unknown algorithm '{args.algo}'. choices: {sorted(ALGOS)}")
        sys.exit(1)
    circuit = builder()
    print("--- resources ---")
    print(format_report(analyze_circuit(circuit)))
    shots = args.shots or qos.kernel.default_shots
    jid = qos.scheduler.submit(circuit, name=args.algo, shots=shots, priority=args.priority)
    qos.scheduler.drain()
    job = qos.scheduler.get(jid)
    print(f"--- job #{jid}: {job.status.value} ---")
    if job.status == JobStatus.DONE:
        for k, v in az.top_k(job.result["counts"]):
            print(f"  {k}: {v}")
    else:
        print("ERROR:", job.error)
        sys.exit(1)


def cmd_scenario(args):
    qos = _boot(args)
    names = sorted(SCENARIOS) if args.name == "all" else [args.name]
    failed = []
    for name in names:
        if name not in SCENARIOS:
            print(f"unknown scenario '{name}'. choices: {sorted(SCENARIOS)}")
            sys.exit(1)
        print(f"\n===== scenario: {name} =====")
        res = SCENARIOS[name]().run(qos.kernel)
        print(res.interpretation)
        print("assumptions:")
        for a in res.assumptions:
            print(f"  - {a}")
        print("verdict:", "PASS" if res.success else "FAIL")
        if not res.success:
            failed.append(name)
    if failed:
        print("\nFAILED:", failed)
        sys.exit(1)
    print("\nAll scenarios passed.")


def cmd_serve(args):
    from quantumos.server import create_app

    qos = _boot(args)
    app = create_app(qos)
    print(f"QuantumOS web UI on http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, debug=False)


def cmd_hardware(args):
    if args.hw_cmd == "save-token":
        from quantumos.hardware import IBMQuantumBackend

        IBMQuantumBackend.save_token(args.token)
        print("token saved (mode 600). It is never printed or logged.")
    elif args.hw_cmd == "backends":
        qos = _boot(args)
        try:
            backends = qos.hardware.backends()
        except RuntimeError as exc:
            print(f"hardware unavailable: {exc}")
            sys.exit(1)
        for b in backends:
            print(b)


def cmd_crypto_demo(args):
    """Cryptanalysis Lab — toy-scale educational demos only."""
    if args.demo == "shor" and args.n not in (15, 21, 33):
        print(f"error: toy demo supports N = 15, 21, 33 only (got {args.n})")
        sys.exit(1)
    if args.demo == "pin" and not 0 <= args.pin <= 9999:
        print(f"error: PIN must be 0..9999 (got {args.pin})")
        sys.exit(1)
    shots = args.shots or 1024
    print("=== Quantum Cryptanalysis Lab (EDUCATIONAL — toy scale only) ===")
    if args.demo == "shor":
        d = CX.shor_demo(args.n, shots=shots)
        print(f"Shor: N={d['N']} -> factors {d['factors']} "
              f"(a={d['a']}, tried {d['a_tried']}, {d['qubits']} qubits)")
        print("top QPE outcomes:", d["top_counts"][:3])
        print("NOTE:", d["reality_note"])
    elif args.demo == "pin":
        d = CX.grover_pin_demo(args.pin, shots=shots)
        print(f"Grover PIN: search space {d['search_space']}, "
              f"found {d['found']} (share {d['dominant_share']:.1%})")
        print(f"  quantum queries: ~{d['grover_iterations']} vs "
              f"classical average tries: ~{d['classical_avg_tries']}")
        print("NOTE:", d["reality_note"])
    elif args.demo == "hash":
        print(CX.format_hash_table())
    print("PQ:", CX.POST_QUANTUM_NOTE)


def cmd_jobs(args):
    qos = _boot(args)
    if args.jobs_cmd == "list":
        rows = qos.history.list(status=args.status, limit=args.limit)
        if not rows:
            print("no recorded jobs yet.")
            return
        for r in rows:
            hw = "QPU" if r["real_hw"] else "sim"
            print(f"#{r['id']:4d} {r['name']:22s} {r['status']:8s} {r['backend']:12s}({hw}) "
                  f"{r['shots']} shots")
    elif args.jobs_cmd == "show":
        try:
            rec = qos.history.get(args.job_id)
        except KeyError as exc:
            print(exc)
            sys.exit(1)
        print(format_record(rec))


def cmd_benchmark(args):
    if args.bench == "qv":
        print(f"=== Quantum Volume: n={args.n} ===")
        r = BM.quantum_volume_run(args.n, noise_model=None, trials=args.trials,
                                  shots=args.shots, seed=11)
        print(f"mean heavy-output prob: {r['mean_heavy_prob']:.3f} "
              f"(±{r['std_heavy_prob']:.3f}), threshold 2/3")
        print("verdict:", "PASS — QV =", r["quantum_volume"] if r["passes"]
              else "FAIL — device does not reach QV", 2 ** args.n)
        print("--- now with realistic device noise ---")
        nm = NZ.noise_model_from_profile()
        r2 = BM.quantum_volume_run(args.n, noise_model=nm, trials=args.trials,
                                   shots=args.shots, seed=11)
        print(f"mean heavy-output prob: {r2['mean_heavy_prob']:.3f}, "
              f"verdict: {'PASS' if r2['passes'] else 'FAIL'}")
    elif args.bench == "rb":
        from qiskit_aer.noise import depolarizing_error
        from qiskit_aer.noise import NoiseModel
        print("=== Randomized Benchmarking (1 qubit) ===")
        r = BM.rb_1q(shots=args.shots, seed=21)
        print(f"ideal simulator: EPC = {r['epc']:.5f} (expect ~0)")
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ["u", "x", "h", "s", "z"])
        r2 = BM.rb_1q(shots=args.shots, seed=21, noise_model=nm)
        print(f"1% depolarizing noise: EPC = {r2['epc']:.4f} (tracks ~0.01)")


def cmd_anneal(args):
    from quantumos.annealing import DWaveAnnealingBackend
    if args.an_cmd == "save-token":
        DWaveAnnealingBackend.save_token(args.token)
        print("D-Wave token saved (mode 600). It is never printed or logged.")
    elif args.an_cmd == "status":
        qos = _boot(args)
        st = qos.annealing.status()
        print("D-Wave annealing backend:")
        print("  configured:", st["configured"])
        print("  note:", st["note"])
    elif args.an_cmd == "maxcut":
        edges = [(0, 1), (1, 2), (0, 2), (2, 3)]
        Q = AN.qubo_from_maxcut(edges)
        exact = AN.qubo_bruteforce(Q)
        print(f"MaxCut QUBO for {edges}: {len(Q)} terms")
        print(f"exact classical ground truth: energy {exact['energy']}, "
              f"sample {exact['sample']}  ({exact['note']})")
        qos = _boot(args)
        try:
            res = qos.annealing.sample_qubo(Q, num_reads=100)
            best = res["results"][0]
            print(f"annealer best: energy {best['energy']}, sample {best['sample']}")
        except RuntimeError as exc:
            print(f"annealer unavailable: {exc}")


def cmd_transpile_demo(args):
    circ = A.grover_circuit(3, 5)
    # make it messy on purpose: add redundant pairs
    circ.h(0)
    circ.h(0)
    circ.x(1)
    circ.x(1)
    profile = NZ.device_profile_5q()
    rep = TP.transpile_report(circ, coupling_map=profile["coupling_map"])
    print(TP.format_report(rep))
    print(f"routed circuit depth: {rep['circuit'].depth()}")


def cmd_mitigate_demo(args):
    from qiskit import QuantumCircuit
    print("=== Readout mitigation demo (2 qubits, 3% readout error) ===")
    nm = NZ.readout_only_model(p0=0.03, p1=0.03, n_qubits=2)
    M = MT.readout_calibration_matrix(2, nm, shots=4000, seed=7)
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure([0, 1], [0, 1])
    from qiskit_aer import AerSimulator
    counts = AerSimulator().run(qc, shots=2000, noise_model=nm,
                                seed_simulator=3).result().get_counts()
    mit = MT.mitigate_counts(counts, M, 2)
    print("raw     :", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    print("mitigated:", {k: round(v) for k, v in sorted(mit.items(), key=lambda kv: -kv[1])})
    print("ideal: {'01': 2000} — mitigation should recover it")
    print()
    print("=== ZNE demo (noisy Bell pair, observable <ZZ>, ideal = 1) ===")
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm2 = NoiseModel()
    nm2.add_all_qubit_quantum_error(depolarizing_error(0.05, 2), ["cx"])
    zne = MT.zne_extrapolate(bell, MT.zz_expectation, nm2, scales=(1, 3, 5),
                             shots=3000, seed=7)
    print("per-scale values:", [round(v, 4) for v in zne["values"]])
    print(f"zero-noise extrapolated: {zne['zero_noise_value']:.4f} (ideal 1.0)")


def main():
    p = argparse.ArgumentParser(prog="qos", description="QuantumOS command line")
    p.add_argument("--qubits", type=int, default=25)
    p.add_argument("--shots", type=int, default=1024)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run-algo", help="run a built-in algorithm")
    r.add_argument("algo", choices=sorted(ALGOS))
    r.add_argument("--shots", type=int, default=None)
    r.add_argument("--priority", type=int, default=0)
    r.set_defaults(func=cmd_run_algo)

    s = sub.add_parser("scenario", help="run scenario(s)")
    s.add_argument("name", help="'all' or one of: " + ", ".join(sorted(SCENARIOS)))
    s.set_defaults(func=cmd_scenario)

    v = sub.add_parser("serve", help="start web UI")
    v.add_argument("--port", type=int, default=5057)
    v.set_defaults(func=cmd_serve)

    h = sub.add_parser("hardware", help="real quantum hardware")
    h.add_argument("hw_cmd", choices=["save-token", "backends"])
    h.add_argument("token", nargs="?", default=None)
    h.set_defaults(func=cmd_hardware)

    sub.add_parser("status", help="show OS status").set_defaults(func=cmd_status)

    c = sub.add_parser("crypto-demo", help="Cryptanalysis Lab (educational)")
    c.add_argument("demo", choices=["shor", "pin", "hash"])
    c.add_argument("--n", type=int, default=21, help="N to factor (15, 21, 33)")
    c.add_argument("--pin", type=int, default=1234, help="4-digit PIN to find")
    c.add_argument("--shots", type=int, default=None)
    c.set_defaults(func=cmd_crypto_demo)

    j = sub.add_parser("jobs", help="persistent job history")
    j.add_argument("jobs_cmd", choices=["list", "show"])
    j.add_argument("job_id", nargs="?", type=int, default=None)
    j.add_argument("--status", default=None)
    j.add_argument("--limit", type=int, default=20)
    j.set_defaults(func=cmd_jobs)

    b = sub.add_parser("benchmark", help="device benchmarks")
    b.add_argument("bench", choices=["qv", "rb"])
    b.add_argument("--n", type=int, default=3, help="qubits for quantum volume")
    b.add_argument("--trials", type=int, default=12)
    b.add_argument("--shots", type=int, default=None)
    b.set_defaults(func=cmd_benchmark)

    an = sub.add_parser("anneal", help="D-Wave annealing backend")
    an.add_argument("an_cmd", choices=["status", "save-token", "maxcut"])
    an.add_argument("token", nargs="?", default=None)
    an.set_defaults(func=cmd_anneal)

    sub.add_parser("transpile-demo", help="transpiler passes before/after report") \
        .set_defaults(func=cmd_transpile_demo)
    sub.add_parser("mitigate-demo", help="readout mitigation + ZNE demos") \
        .set_defaults(func=cmd_mitigate_demo)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
