"""QuantumOS (VQOS) — a quantum computer operating system.

Local simulator + real QPU support (IBM Quantum, D-Wave annealing),
with a priority scheduler, sessions, persistent job history, noise
models, transpiler, error mitigation, benchmarks and visualization.
"""

from .kernel import QuantumKernel
from .scheduler import JobScheduler, Job, JobStatus
from .qubits import QubitManager, QubitRegister
from .resources import analyze_circuit
from .sessions import SessionManager, Session
from .qfs import save_circuit, load_circuit, list_circuits
from .system import QuantumOS
from .hardware import IBMQuantumBackend
from .annealing import DWaveAnnealingBackend
from .jobs_db import JobHistory
from .runtime import VariationalSession
from . import noise
from . import transpile
from . import mitigation
from . import benchmarks
from . import viz
from . import advanced_algorithms
from . import annealing

__version__ = "1.1.0"
__all__ = [
    "QuantumKernel",
    "JobScheduler",
    "Job",
    "JobStatus",
    "QubitManager",
    "QubitRegister",
    "analyze_circuit",
    "SessionManager",
    "Session",
    "save_circuit",
    "load_circuit",
    "list_circuits",
    "QuantumOS",
    "IBMQuantumBackend",
    "DWaveAnnealingBackend",
    "JobHistory",
    "VariationalSession",
    "noise",
    "transpile",
    "mitigation",
    "benchmarks",
    "viz",
    "advanced_algorithms",
    "annealing",
]
