"""Session management: multiple isolated quantum programs at once.

A session owns: its qubit registers (auto-freed on close), its submitted
job ids, and a scratch namespace. Like OS user sessions.
"""

import itertools
import logging
import time

log = logging.getLogger("quantumos.sessions")


class Session:
    def __init__(self, session_id, name, qubit_manager):
        self.session_id = session_id
        self.name = name
        self.created_at = time.time()
        self._qm = qubit_manager
        self._owner_tag = f"session:{session_id}"
        self.registers = []   # QubitRegister objects
        self.job_ids = []     # submitted job ids
        self.scratch = {}     # free-form per-session storage
        self.active = True

    def _guard(self):
        if not self.active:
            raise RuntimeError(f"session #{self.session_id} is closed")

    def allocate_qubits(self, n):
        self._guard()
        reg = self._qm.allocate(n, owner=self._owner_tag)
        self.registers.append(reg)
        return reg

    def close(self):
        """Release all resources owned by this session."""
        self._qm.free_owner(self._owner_tag)
        self.registers.clear()
        self.active = False
        log.info("session #%d '%s' closed", self.session_id, self.name)


class SessionManager:
    def __init__(self, qubit_manager):
        self._qm = qubit_manager
        self._sessions = {}
        self._ids = itertools.count(1)

    def create(self, name="session"):
        s = Session(next(self._ids), name, self._qm)
        self._sessions[s.session_id] = s
        log.info("session #%d '%s' created", s.session_id, name)
        return s

    def get(self, session_id):
        s = self._sessions.get(session_id)
        if s is None:
            raise KeyError(f"no such session: {session_id}")
        return s

    def close(self, session_id):
        self.get(session_id).close()

    def list(self, active_only=True):
        sessions = list(self._sessions.values())
        if active_only:
            sessions = [s for s in sessions if s.active]
        return sessions
