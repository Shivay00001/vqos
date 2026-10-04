"""Qubit register manager: the OS memory manager for qubits.

Allocates fixed qubit registers to "processes" (sessions), tracks ownership,
and enforces isolation — one process cannot touch another's qubits.
"""

import itertools
import logging

log = logging.getLogger("quantumos.qubits")


class QubitRegister:
    def __init__(self, reg_id, qubits, owner):
        self.reg_id = reg_id
        self.qubits = list(qubits)  # physical qubit indices on the kernel
        self.owner = owner
        self.size = len(qubits)

    def __repr__(self):
        return f"<QubitRegister id={self.reg_id} qubits={self.qubits} owner={self.owner}>"


class QubitManager:
    """Owns the machine's qubit pool and hands out isolated registers."""

    def __init__(self, total_qubits=25):
        if total_qubits < 1:
            raise ValueError("total_qubits must be >= 1")
        self.total_qubits = total_qubits
        self._free = list(range(total_qubits))
        self._allocated = {}  # reg_id -> QubitRegister
        self._ids = itertools.count(1)

    def allocate(self, n_qubits, owner="anonymous"):
        """Allocate n qubits to owner. Raises if not enough are free."""
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if len(self._free) < n_qubits:
            raise RuntimeError(
                f"only {len(self._free)} qubits free, {n_qubits} requested by '{owner}'. "
                "Free a register first."
            )
        qubits = [self._free.pop(0) for _ in range(n_qubits)]
        reg = QubitRegister(next(self._ids), qubits, owner)
        self._allocated[reg.reg_id] = reg
        log.info("allocated %s", reg)
        return reg

    def free(self, reg_id):
        reg = self._allocated.pop(reg_id, None)
        if reg is None:
            raise KeyError(f"no allocated register id={reg_id}")
        self._free.extend(sorted(reg.qubits))
        self._free.sort()
        log.info("freed register id=%d (%d qubits)", reg_id, reg.size)

    def free_owner(self, owner):
        """Free every register owned by `owner` (session teardown)."""
        for reg_id in [r for r, reg in self._allocated.items() if reg.owner == owner]:
            self.free(reg_id)

    def status(self):
        return {
            "total": self.total_qubits,
            "free": len(self._free),
            "allocated": len(self._allocated),
            "registers": [
                {"id": r.reg_id, "qubits": r.qubits, "owner": r.owner}
                for r in self._allocated.values()
            ],
        }
