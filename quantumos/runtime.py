"""Hybrid runtime: Qiskit-Runtime-style variational sessions.

A VariationalSession binds a parameterized quantum program to a classical
optimizer. Each optimizer iteration evaluates the objective on the quantum
kernel; every evaluation is recorded (iteration, parameters, value,
timestamp, quantum-eval count) and the full history can be persisted to
disk and reloaded. This is how VQE/QAOA should run as a *session*, not a
one-shot script.
"""

import json
import logging
import os
import time

import numpy as np

log = logging.getLogger("quantumos.runtime")


class VariationalSession:
    """Classical-optimizer loop over a quantum objective with full history.

    objective(params) -> float. The objective is expected to call the
    quantum kernel (each call should bump session.note_quantum_eval()).
    """

    def __init__(self, objective, x0, name="variational", optimizer="nelder-mead",
                 maxiter=200, tol=1e-6, history_path=None):
        from .algorithms import nelder_mead  # reuse the tested optimizer

        self.objective = objective
        self.x0 = np.asarray(x0, dtype=float)
        self.name = name
        self.maxiter = maxiter
        self.tol = tol
        self.history_path = history_path
        self._nm = nelder_mead
        self.history = []          # list of dicts
        self.quantum_evals = 0
        self.best = {"params": None, "value": float("inf")}
        self._t0 = None

    # -- instrumentation -------------------------------------------------
    def note_quantum_eval(self, n=1):
        self.quantum_evals += n

    def _wrapped(self, x):
        t0 = time.time()
        val = float(self.objective(np.asarray(x, dtype=float)))
        entry = {
            "iteration": len(self.history),
            "params": [float(v) for v in np.asarray(x).ravel()],
            "value": val,
            "quantum_evals_so_far": self.quantum_evals,
            "eval_time_s": round(time.time() - t0, 4),
            "timestamp": time.time(),
        }
        self.history.append(entry)
        if val < self.best["value"]:
            self.best = {"params": entry["params"], "value": val}
        return val

    # -- run --------------------------------------------------------------
    def run(self):
        self._t0 = time.time()
        x, f = self._nm(self._wrapped, self.x0, maxiter=self.maxiter, tol=self.tol)
        self.wall_time_s = time.time() - self._t0
        log.info("session '%s' done: best=%f in %d evals", self.name, f,
                 len(self.history))
        if self.history_path:
            self.save(self.history_path)
        return {"params": [float(v) for v in x], "value": float(f),
                "evals": len(self.history),
                "quantum_evals": self.quantum_evals,
                "wall_time_s": round(self.wall_time_s, 3)}

    # -- persistence -------------------------------------------------------
    def save(self, path=None):
        path = path or self.history_path
        if not path:
            raise ValueError("no history path given")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "name": self.name,
            "x0": [float(v) for v in self.x0],
            "best": self.best,
            "quantum_evals": self.quantum_evals,
            "history": self.history,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        log.info("session history saved to %s (%d entries)", path, len(self.history))
        return path

    @classmethod
    def load(cls, path, objective):
        with open(path) as f:
            payload = json.load(f)
        sess = cls(objective, payload["x0"], name=payload["name"])
        sess.history = payload["history"]
        sess.best = payload["best"]
        sess.quantum_evals = payload["quantum_evals"]
        sess.history_path = path
        return sess

    def summary(self):
        vals = [h["value"] for h in self.history]
        return {
            "name": self.name,
            "evals": len(self.history),
            "quantum_evals": self.quantum_evals,
            "best_value": self.best["value"],
            "first_value": vals[0] if vals else None,
            "improvement": (vals[0] - self.best["value"]) if vals else 0.0,
        }
