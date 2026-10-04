"""QuantumOS web UI: submit jobs, watch the queue, inspect results."""

import io

from flask import Flask, jsonify, redirect, render_template_string, request, url_for

from . import algorithms as A
from . import analysis as az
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
<p><a href="/">status</a> · <a href="/submit">submit job</a> · <a href="/scenarios">scenarios</a></p>
{{body}}
</body></html>
"""


def create_app(qos):
    app = Flask("quantumos")

    def page(body):
        return render_template_string(PAGE, body=body)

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
        algo = request.form["algo"]
        shots = int(request.form.get("shots", 1024))
        prio = int(request.form.get("priority", 0))
        builders = {
            "grover": lambda: A.grover_circuit(4, 5),
            "deutsch_jozsa": lambda: A.deutsch_jozsa_circuit(3, "balanced"),
            "bernstein_vazirani": lambda: A.bernstein_vazirani_circuit("1011"),
            "teleport_demo": lambda: A.teleportation_circuit("one"),
            "superdense": lambda: A.superdense_circuit("10"),
        }
        if algo not in builders:
            return page("<p class=bad>unknown algorithm</p>"), 400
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

    return app
