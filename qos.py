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
        for b in qos.hardware.backends():
            print(b)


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

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
