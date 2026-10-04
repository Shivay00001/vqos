"""QuantumOS — a quantum computer operating system (local simulator + real QPU support)."""

from .kernel import QuantumKernel
from .scheduler import JobScheduler, Job, JobStatus
from .qubits import QubitManager, QubitRegister
from .resources import analyze_circuit
from .sessions import SessionManager, Session
from .qfs import save_circuit, load_circuit, list_circuits
from .system import QuantumOS

__version__ = "1.0.0"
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
]
