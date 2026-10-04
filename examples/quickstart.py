"""QuantumOS quickstart: boot, run Grover, run a scenario, save a circuit."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantumos import QuantumOS, algorithms as A, save_circuit
from quantumos.scenarios import SCENARIOS

qos = QuantumOS()

# 1. Run an algorithm through the job scheduler
jid = qos.scheduler.submit(A.grover_circuit(4, 5), name="grover-search", shots=1024)
qos.scheduler.drain()
job = qos.scheduler.get(jid)
print("Grover top outcomes:", sorted(job.result["counts"].items(), key=lambda kv: -kv[1])[:3])

# 2. Run a real-world scenario
res = SCENARIOS["warehouse-search"]().run(qos.kernel)
print("Scenario:", res.interpretation)

# 3. Save a circuit to the quantum filesystem
save_circuit(A.bernstein_vazirani_circuit("1011"), "bv-demo", directory="qfs")
print("Saved bv-demo.qasm + .json in ./qfs/")
