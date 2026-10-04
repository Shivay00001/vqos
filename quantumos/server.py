"""QuantumOS web UI: submit jobs, watch the queue, inspect results."""

import math

import numpy as np
from flask import Flask, jsonify, redirect, render_template_string, request, url_for, Response

from . import algorithms as A
from . import advanced_algorithms as AA
from . import analysis as az
from . import cryptanalysis as CX
from . import viz as VZ
from .resources import analyze_circuit, format_report
from .scenarios import SCENARIOS

PAGE = """
<!doctype html><html><head><title>QuantumOS</title>
<style>body{font-family:monospace;max-width:900px;margin:2em auto;background:#0b0e14;color:#c9d1d9}
a{color:#58a6ff}table{border-collapse:collapse;width:100%}td,th{border:1px solid #30363d;padding:6px}
pre{background:#161b22;padding:1em;overflow:auto}.ok{color:#3fb950}.bad{color:#f85149}
button,input,select{background:#161b22;color:#c9d1d9;border:1px solid #30363d;padding:6px}</style>
</head><body>
<h1>⚛ QuantumOS</h1>
<p><a href="/">status</a> · <a href="/submit">submit job</a> · <a href="/scenarios">scenarios</a> · <a href="/crypto">cryptanalysis lab</a> · <a href="/visualize">visualize</a></p>
{{body}}
</body></html>
"""


def create_app(qos):
    app = Flask("quantumos")

    def page(body):
        return render_template_string(PAGE, body=body)

    def bad_request(msg):
        return page(f"<p class=bad>bad request: {msg}</p>"), 400

    def parse_int(raw, name, minimum=None, maximum=None):
        """Parse an int form/query param; returns (value, error_response)."""
        try:
            v = int(raw)
        except (TypeError, ValueError):
            return None, bad_request(f"'{name}' must be an integer, got {raw!r}")
        if minimum is not None and v < minimum:
            return None, bad_request(f"'{name}' must be >= {minimum}, got {v}")
        if maximum is not None and v > maximum:
            return None, bad_request(f"'{name}' must be <= {maximum}, got {v}")
        return v, None

    @app.get("/")
    def index():
        st = qos.status()
        rows = "".join(
            f"<tr><td>#{j.job_id}</td><td>{j.name}</td><td>{j.status}</td>"
            f"<td>{j.backend}</td><td><a href='/jobs/{j.job_id}'>view</a></td></tr>"
            for j in qos.scheduler.list()
        )
        body = f"<h2>System status</h2><pre>{st['qubits']['free']}/{st['qubits']['total']} qubits free · "
        body += f"IBM: {'yes' if st['ibm_configured'] else 'no'}</pre>"
        body += f"<h2>Jobs</h2><table><tr><th>id</th><th>name</th><th>status</th><th>backend</th><th></th></tr>{rows}</table>"
        return page(body)

    @app.get("/submit")
    def submit_form():
        opts = "".join(f"<option>{n}</option>" for n in
                       ["grover", "deutsch_jozsa", "bernstein_vazirani", "teleport_demo", "superdense"])
        return page(f"""<h2>Submit job</h2><form method=post action="/submit">
          algorithm <select name=algo>{opts}</select><br><br>
          shots <input name=shots value=1024><br><br>
          priority <input name=priority value=0><br><br>
          <button>queue + run</button></form>""")

    @app.post("/submit")
    def submit():
        algo = request.form.get("algo", "")
        shots, err = parse_int(request.form.get("shots", 1024), "shots", minimum=1, maximum=1_000_000)
        if err:
            return err
        prio, err = parse_int(request.form.get("priority", 0), "priority", minimum=-1000, maximum=1000)
        if err:
            return err
        builders = {
            "grover": lambda: A.grover_circuit(4, 5),
            "deutsch_jozsa": lambda: A.deutsch_jozsa_circuit(3, "balanced"),
            "bernstein_vazirani": lambda: A.bernstein_vazirani_circuit("1011"),
            "teleport_demo": lambda: A.teleportation_circuit("one"),
            "superdense": lambda: A.superdense_circuit("10"),
        }
        if algo not in builders:
            return bad_request(f"unknown algorithm {algo!r}")
        circuit = builders[algo]()
        jid = qos.scheduler.submit(circuit, name=algo, shots=shots, priority=prio)
        qos.scheduler.drain()
        return redirect(url_for("job_view", job_id=jid))

    @app.get("/jobs/<int:job_id>")
    def job_view(job_id):
        try:
            j = qos.scheduler.get(job_id)
        except KeyError:
            return page("<p class=bad>no such job</p>"), 404
        counts = (j.result or {}).get("counts", {})
        top = az.top_k(counts)
        body = f"<h2>Job #{j.job_id} — {j.name}</h2><p>status: <b>{j.status}</b> backend: {j.backend}</p>"
        if j.error:
            body += f"<p class=bad>{j.error}</p>"
        if counts:
            rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in top)
            body += f"<h3>Top outcomes</h3><table><tr><th>bit-string</th><th>counts</th></tr>{rows}</table>"
        return page(body)

    @app.get("/scenarios")
    def scenarios():
        items = "".join(
            f"<li><b>{k}</b> — {cls.description[:90]}… "
            f"<a href='/scenarios/{k}/run'>run</a></li>"
            for k, cls in SCENARIOS.items()
        )
        return page(f"<h2>Scenarios</h2><ul>{items}</ul>")

    @app.get("/scenarios/<name>/run")
    def scenario_run(name):
        cls = SCENARIOS.get(name)
        if not cls:
            return page("<p class=bad>unknown scenario</p>"), 404
        res = cls().run(qos.kernel)
        verdict = "PASS" if res.success else "FAIL"
        clsname = "ok" if res.success else "bad"
        body = f"<h2>{name} — <span class={clsname}>{verdict}</span></h2>"
        body += f"<p>{res.interpretation}</p><h3>Assumptions</h3><ul>"
        body += "".join(f"<li>{a}</li>" for a in res.assumptions) + "</ul>"
        body += f"<pre>{res.raw}</pre>"
        return page(body)

    @app.get("/api/status")
    def api_status():
        return jsonify(qos.status())

    # ---------------- Cryptanalysis Lab (educational, toy scale) ----------------
    @app.get("/crypto")
    def crypto_home():
        body = """<h2>🔐 Cryptanalysis Lab <small>(educational — toy scale only)</small></h2>
        <p>How quantum computers <i>would</i> attack crypto — demonstrated on tiny
        toy inputs. <b>Not a password cracker. Not a hacking tool.</b></p>
        <h3>Shor factoring demos</h3><ul>
        <li><a href="/crypto/shor?n=15">N=15</a> · <a href="/crypto/shor?n=21">N=21</a> ·
            <a href="/crypto/shor?n=33">N=33</a></li></ul>
        <h3>Grover demos</h3>
        <form method=get action="/crypto/pin">4-digit PIN
          <input name=pin value=1234 size=6> <button>find it</button></form>
        <p><a href="/crypto/hash">classical vs quantum security-bits table</a></p>"""
        return page(body)

    @app.get("/crypto/shor")
    def crypto_shor():
        n, err = parse_int(request.args.get("n", 21), "n")
        if err:
            return err
        if n not in (15, 21, 33):
            return bad_request("toy demo supports N = 15, 21, 33 only")
        d = CX.shor_demo(n, shots=1024)
        body = f"<h2>Shor: N={d['N']} → factors {d['factors']}</h2>"
        body += f"<p>a={d['a']} (tried {d['a_tried']}), {d['qubits']} qubits</p>"
        body += f"<p><b>NOTE:</b> {d['reality_note']}</p>"
        body += f"<p><b>Quantum-safe:</b> {d['post_quantum']}</p>"
        body += "<p><a href='/crypto'>← back</a></p>"
        return page(body)

    @app.get("/crypto/pin")
    def crypto_pin():
        pin, err = parse_int(request.args.get("pin", 1234), "pin", minimum=0, maximum=9999)
        if err:
            return err
        d = CX.grover_pin_demo(pin, shots=256)
        body = f"<h2>Grover 4-digit PIN: found {d['found']}</h2>"
        body += (f"<p>search space {d['search_space']}, dominant share "
                 f"{d['dominant_share']:.1%}</p>")
        body += (f"<p>quantum queries ~{d['grover_iterations']} vs classical "
                 f"average ~{d['classical_avg_tries']} tries</p>")
        body += f"<p><b>NOTE:</b> {d['reality_note']}</p>"
        body += f"<p><b>Quantum-safe:</b> {d['post_quantum']}</p>"
        body += "<p><a href='/crypto'>← back</a></p>"
        return page(body)

    @app.get("/crypto/hash")
    def crypto_hash():
        body = "<h2>Security bits: classical vs quantum</h2>"
        body += f"<pre>{CX.format_hash_table()}</pre>"
        body += "<p><a href='/crypto'>← back</a></p>"
        return page(body)

    # ---------------- Visualization ----------------
    @app.get("/visualize")
    def visualize():
        demos = {
            "bell": "Bell pair (bloch + histogram)",
            "grover": "Grover 2-qubit (circuit + histogram)",
            "qft": "QFT 3-qubit (circuit diagram)",
        }
        algo = request.args.get("algo", "bell")
        if algo not in demos:
            return bad_request(f"unknown demo {algo!r}")
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        body = "<h2>Visualize</h2><p>"
        body += " · ".join(f"<a href='/visualize?algo={k}'>{k}</a>" for k in demos)
        body += "</p>"
        if algo == "bell":
            qc = QuantumCircuit(2, 2)
            qc.h(0)
            qc.cx(0, 1)
            qc.measure([0, 1], [0, 1])
            # Bloch sphere needs a pure single-qubit state: show |+> (the
            # state of qubit 0 right after its H, before entanglement).
            plus = np.array([1 / math.sqrt(2), 1 / math.sqrt(2)])
            import base64
            bloch = VZ.bloch_png(plus, title="qubit 0 after H: |+>")
            b64 = base64.b64encode(bloch).decode()
            body += ("<h3>Bloch sphere — |+⟩ state</h3>"
                     f"<img src='data:image/png;base64,{b64}'>")
            hist = VZ.histogram_png({"00": 512, "11": 512}, title="ideal Bell outcomes")
            b64h = base64.b64encode(hist).decode()
            body += f"<h3>Outcome histogram (ideal)</h3><img src='data:image/png;base64,{b64h}'>"
        elif algo == "grover":
            qc = A.grover_circuit(2, 3, iterations=1)
            body += f"<h3>Grover circuit (2 qubits, marked 3)</h3><pre>{VZ.circuit_text(qc)}</pre>"
        elif algo == "qft":
            qc = A.qft_circuit(3)
            body += f"<h3>QFT circuit (3 qubits)</h3><pre>{VZ.circuit_text(qc)}</pre>"
        return page(body)

    @app.get("/jobs/<int:job_id>/histogram.png")
    def job_histogram(job_id):
        try:
            j = qos.scheduler.get(job_id)
        except KeyError:
            return page("<p class=bad>no such job</p>"), 404
        counts = (j.result or {}).get("counts", {})
        if not counts:
            return bad_request("job has no counts to plot")
        png = VZ.histogram_png(counts, title=f"job #{job_id} outcomes")
        return Response(png, mimetype="image/png")

    @app.get("/jobs/<int:job_id>/diagram.png")
    def job_diagram(job_id):
        try:
            j = qos.scheduler.get(job_id)
        except KeyError:
            return page("<p class=bad>no such job</p>"), 404
        if j.circuit is None:
            return bad_request("job has no circuit")
        png = VZ.circuit_png(j.circuit)
        return Response(png, mimetype="image/png")

    return app
