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
from quantumos import analysis as az  # noqa: E402
from quantumos import cryptanalysis as CX  # noqa: E402
from quantumos.resources import analyze_circuit, format_report  # noqa: E402
from quantumos.scenarios import SCENARIOS  # noqa: E402


def _boot(args):
    return QuantumOS(max_qubits=args.qubits, default_shots=args.shots)


ALGOS = {
    "grover": lambda: A.grover_circuit(4, 5),
    "deutsch_jozsa": lambda: A.deutsch_jozsa_circuit(3, "balanced"),
    "bernstein_vazirani": lambda: A.bernstein_vazirani_circuit("1011"),
    "qft_demo": lambda: A.qft_circuit(3),
    "teleport": lambda: A.teleportation_circuit("one"),
    "superdense": lambda: A.superdense_circuit("10"),
    "shor15": lambda: A.shor_15_circuit(),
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

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
