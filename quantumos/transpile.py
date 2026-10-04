"""QuantumOS transpiler: real compilation passes for quantum circuits.

Passes (each a genuine transformation, verified by tests):
  1. to_basis        — decompose to a target basis set (via qiskit transpile)
  2. cancel_inverses — remove adjacent inverse gate pairs (exact unitary check)
  3. merge_1q        — fuse consecutive single-qubit gates into one U
  4. layout_and_route— map virtual qubits onto a device coupling map,
                       inserting SWAPs for non-adjacent two-qubit gates

transpile_report() runs the full pipeline and reports depth / op counts
before vs after each stage — the numbers are measured, not estimated.
"""

import logging
import math
from collections import deque

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

log = logging.getLogger("quantumos.transpile")

BASIS_1Q = {"u", "u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "y", "z", "s", "t", "sdg", "id"}


# --------------------------------------------------------------------------
# pass 1: basis decomposition
# --------------------------------------------------------------------------
def to_basis(circuit, basis=("u", "cx")):
    """Decompose every gate into the target basis set."""
    return transpile(circuit, basis_gates=list(basis), optimization_level=0)


# --------------------------------------------------------------------------
# pass 2: inverse cancellation
# --------------------------------------------------------------------------
def _is_unitary_inverse(op1, qubits1, op2, qubits2):
    if qubits1 != qubits2 or len(qubits1) > 2:
        return False
    try:
        m1 = Operator(op1).data
        m2 = Operator(op2).data
    except Exception:  # not a unitary op (measure, reset, ...)
        return False
    return np.allclose(m2 @ m1, np.eye(m1.shape[0]), atol=1e-10)


def cancel_inverses(circuit):
    """Remove adjacent inverse pairs (H-H, X-X, CX-CX, S-Sdg, ...) on the
    same qubits. A pair cancels only if the two ops are consecutive on
    EVERY qubit they touch. Barriers are preserved. Returns (new, removed).
    """
    data = list(circuit.data)
    removed = 0
    changed = True
    while changed:
        changed = False
        touch = {}
        for i, inst in enumerate(data):
            if inst.operation.name == "barrier":
                continue
            for q in {circuit.find_bit(b).index for b in inst.qubits}:
                touch.setdefault(q, []).append(i)
        skip = set()
        for i, inst in enumerate(data):
            if i in skip or inst.operation.name == "barrier":
                continue
            qs = tuple(circuit.find_bit(b).index for b in inst.qubits)
            succ = set()
            ok = True
            for q in qs:
                lst = touch[q]
                pos = lst.index(i)
                if pos + 1 >= len(lst):
                    ok = False
                    break
                succ.add(lst[pos + 1])
            if not ok or len(succ) != 1:
                continue
            j = succ.pop()
            if j in skip:
                continue
            qsj = tuple(circuit.find_bit(b).index for b in data[j].qubits)
            if qs != qsj:
                continue
            if _is_unitary_inverse(inst.operation, qs, data[j].operation, qsj):
                skip.add(i)
                skip.add(j)
                removed += 2
                changed = True
        if changed:
            data = [inst for i, inst in enumerate(data) if i not in skip]
    out = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for inst in data:
        out.append(inst.operation, inst.qubits, inst.clbits)
    return out, removed


# --------------------------------------------------------------------------
# pass 3: single-qubit gate merging
# --------------------------------------------------------------------------
def _u_params(mat):
    """Decompose a 2x2 unitary into U(theta, phi, lam) parameters."""
    from qiskit.synthesis import OneQubitEulerDecomposer

    return OneQubitEulerDecomposer("U").angles(mat)


def merge_1q(circuit):
    """Fuse maximal runs of single-qubit unitary gates into one U gate per
    run. Two-qubit gates, measurements and barriers break runs.
    Returns (new_circuit, n_fused) where n_fused = gates removed by fusion.
    """
    nq, nc = circuit.num_qubits, circuit.num_clbits
    out = QuantumCircuit(nq, nc)
    pending = {}  # qubit -> list of (2x2 matrices) in run order
    fused = 0

    def flush():
        nonlocal fused
        for q in sorted(pending):
            mats = pending[q]
            if not mats:
                continue
            total = mats[0]
            for m in mats[1:]:
                total = m @ total
            if len(mats) > 1:
                fused += len(mats) - 1
            if np.allclose(total, np.eye(2), atol=1e-10):
                continue  # whole run was identity
            theta, phi, lam = _u_params(total)
            out.u(theta, phi, lam, q)
        pending.clear()

    for inst in circuit.data:
        name = inst.operation.name
        qs = [circuit.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            flush()
            out.barrier(*qs)
        elif len(qs) == 1 and name not in ("measure", "reset"):
            try:
                mat = Operator(inst.operation).data
            except Exception:
                flush()
                out.append(inst.operation, inst.qubits, inst.clbits)
                continue
            if mat.shape == (2, 2):
                pending.setdefault(qs[0], []).append(mat)
                continue
            flush()
            out.append(inst.operation, inst.qubits, inst.clbits)
        else:
            flush()
            cbs = inst.clbits
            out.append(inst.operation, [out.qubits[q] for q in qs],
                       [out.clbits[circuit.find_bit(c).index] for c in cbs])
    flush()
    return out, fused


# --------------------------------------------------------------------------
# pass 4: layout + routing on a coupling map
# --------------------------------------------------------------------------
def _shortest_path(a, b, coupling):
    adj = {}
    for x, y in coupling:
        adj.setdefault(x, []).append(y)
        adj.setdefault(y, []).append(x)
    prev = {a: None}
    dq = deque([a])
    while dq:
        u = dq.popleft()
        if u == b:
            break
        for w in adj.get(u, []):
            if w not in prev:
                prev[w] = u
                dq.append(w)
    if b not in prev:
        raise ValueError(f"qubits {a} and {b} are not connected by the coupling map")
    path, u = [], b
    while u is not None:
        path.append(u)
        u = prev[u]
    return path[::-1]


def _connected(a, b, edge_set):
    return (a, b) in edge_set or (b, a) in edge_set


def layout_and_route(circuit, coupling_map):
    """Naive-but-real router: identity initial layout, SWAP insertion along
    shortest paths for two-qubit gates on unconnected pairs.

    Returns (routed_circuit, info) with swap count and final layout.
    Measurements follow their (possibly moved) virtual qubits.
    """
    edge_set = set()
    for x, y in coupling_map:
        edge_set.add((x, y))
        edge_set.add((y, x))
    n = circuit.num_qubits
    v2p = list(range(n))  # virtual -> physical
    p2v = list(range(n))  # physical -> virtual
    out = QuantumCircuit(n, circuit.num_clbits)
    swaps = 0

    def phys(qs):
        return [v2p[q] for q in qs]

    for inst in circuit.data:
        qs = [circuit.find_bit(q).index for q in inst.qubits]
        cs = [circuit.find_bit(c).index for c in inst.clbits]
        if len(qs) == 2 and inst.operation.name != "barrier":
            pa, pb = v2p[qs[0]], v2p[qs[1]]
            if not _connected(pa, pb, edge_set):
                path = _shortest_path(pa, pb, coupling_map)
                for x, y in zip(path, path[1:]):
                    out.swap(x, y)
                    swaps += 1
                    va, vb = p2v[x], p2v[y]
                    p2v[x], p2v[y] = vb, va
                    v2p[va], v2p[vb] = y, x
        pq = phys(qs)
        out.append(inst.operation, [out.qubits[p] for p in pq],
                   [out.clbits[c] for c in cs])
    return out, {"swaps_inserted": swaps, "final_layout_v2p": v2p}


# --------------------------------------------------------------------------
# pipeline + report
# --------------------------------------------------------------------------
def _stats(circuit):
    return {
        "depth": circuit.depth(),
        "ops": dict(circuit.count_ops()),
        "qubits": circuit.num_qubits,
    }


def transpile_report(circuit, coupling_map=None, basis=("u", "cx")):
    """Run the full pipeline; return stage-by-stage measured statistics."""
    stages = {"input": _stats(circuit)}
    c1 = to_basis(circuit, basis)
    stages["basis_decomposed"] = _stats(c1)
    c2, removed = cancel_inverses(c1)
    s = _stats(c2)
    s["pairs_cancelled"] = removed // 2
    stages["inverse_cancelled"] = s
    c3, fused = merge_1q(c2)
    s = _stats(c3)
    s["gates_fused"] = fused
    stages["merged_1q"] = s
    info = {}
    if coupling_map is not None:
        c4, info = layout_and_route(c3, coupling_map)
        s = _stats(c4)
        s.update(info)
        stages["routed"] = s
    else:
        c4 = c3
    return {"stages": stages, "circuit": c4, "route_info": info}


def format_report(report):
    lines = []
    for stage, st in report["stages"].items():
        extra = ""
        if "pairs_cancelled" in st:
            extra += f" cancelled_pairs={st['pairs_cancelled']}"
        if "gates_fused" in st:
            extra += f" fused={st['gates_fused']}"
        if "swaps_inserted" in st:
            extra += f" swaps={st['swaps_inserted']}"
        lines.append(f"{stage:18s} depth={st['depth']:4d} ops={st['ops']}{extra}")
    return "\n".join(lines)
