"""Visualization for QuantumOS: circuit diagrams, Bloch sphere,
measurement histograms — as text and as PNG files (wired into the web UI).

The Bloch sphere is rendered with a hand-rolled orthographic projection
(2D matplotlib only) because the environment's mplot3d is unavailable;
the math is exact: (x, y, z) = (2 Re(a* b), 2 Im(a* b), |a|^2 - |b|^2).
"""

import io
import logging
import math

import numpy as np

log = logging.getLogger("quantumos.viz")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch
    _MPL = True
except Exception as exc:  # pragma: no cover - environment without mpl
    log.warning("matplotlib unavailable: %s", exc)
    _MPL = False


def _need_mpl():
    if not _MPL:
        raise RuntimeError("matplotlib is required for PNG visualization")


# --------------------------------------------------------------------------
# circuit diagrams
# --------------------------------------------------------------------------
def circuit_text(circuit):
    """ASCII circuit diagram (qiskit text drawer)."""
    return str(circuit.draw(output="text"))


def circuit_png(circuit, path=None):
    """Matplotlib circuit diagram -> PNG file (or bytes if path=None)."""
    _need_mpl()
    fig = circuit.draw(output="mpl")
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        return path
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Bloch sphere (manual orthographic projection)
# --------------------------------------------------------------------------
def bloch_vector(state):
    """(x, y, z) Bloch vector of a single-qubit statevector-like [a, b]."""
    a, b = complex(state[0]), complex(state[1])
    n = abs(a) ** 2 + abs(b) ** 2
    if n == 0:
        raise ValueError("zero state")
    a, b = a / math.sqrt(n), b / math.sqrt(n)
    x = 2 * (a.real * b.real + a.imag * b.imag)
    y = 2 * (a.imag * b.real - a.real * b.imag)
    z = abs(a) ** 2 - abs(b) ** 2
    return x, y, z


def _project(x, y, z, elev=0.42, azim=0.5):
    """Orthographic projection: rotate then drop depth axis."""
    # rotate about z by azim, then about x by elev
    x1 = x * math.cos(azim) - y * math.sin(azim)
    y1 = x * math.sin(azim) + y * math.cos(azim)
    y2 = y1 * math.cos(elev) - z * math.sin(elev)
    return x1, y2


def bloch_png(state, path=None, title="Bloch sphere"):
    """Render the Bloch sphere of a single-qubit state -> PNG."""
    _need_mpl()
    x, y, z = bloch_vector(state)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.set_aspect("equal")
    ax.axis("off")
    # sphere outline
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1.5, color="#8b949e"))
    # equator (projected ellipse)
    t = np.linspace(0, 2 * np.pi, 200)
    ex, ey = _project(np.cos(t), np.sin(t), np.zeros_like(t))
    ax.plot(ex, ey, color="#30363d", lw=1)
    # z axis
    zx0, zy0 = _project(0, 0, -1.15)
    zx1, zy1 = _project(0, 0, 1.15)
    ax.plot([zx0, zx1], [zy0, zy1], color="#8b949e", lw=1)
    ax.text(zx1 * 1.02, zy1 * 1.02, "|0⟩", color="#c9d1d9", fontsize=11,
            ha="center", va="center")
    ax.text(zx0 * 1.02, zy0 * 1.02, "|1⟩", color="#c9d1d9", fontsize=11,
            ha="center", va="center")
    # x axis
    xx0, xy0 = _project(-1.15, 0, 0)
    xx1, xy1 = _project(1.15, 0, 0)
    ax.plot([xx0, xx1], [xy0, xy1], color="#30363d", lw=1)
    ax.text(xx1 * 1.02, xy1 * 1.02, "x", color="#8b949e", fontsize=10)
    # state vector arrow
    px, py = _project(x, y, z)
    ax.add_patch(FancyArrowPatch((0, 0), (px, py), arrowstyle="-|>",
                                 mutation_scale=16, lw=2, color="#f85149"))
    ax.plot(px, py, "o", color="#f85149", ms=5)
    ax.text(0, -1.32, f"({x:+.2f}, {y:+.2f}, {z:+.2f})", color="#8b949e",
            fontsize=9, ha="center")
    ax.set_title(title, color="#c9d1d9", fontsize=12)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.55, 1.45)
    fig.patch.set_facecolor("#0b0e14")
    ax.set_facecolor("#0b0e14")
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return path
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# measurement histograms
# --------------------------------------------------------------------------
def histogram_png(counts, path=None, title="Measurement outcomes", top=16):
    """Bar chart of counts -> PNG."""
    _need_mpl()
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    if not items:
        raise ValueError("no counts to plot")
    labels, vals = zip(*items)
    fig, ax = plt.subplots(figsize=(max(5, len(items) * 0.55), 3.6))
    bars = ax.bar(range(len(items)), vals, color="#58a6ff", edgecolor="#0b0e14")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8, color="#c9d1d9")
    ax.set_ylabel("counts", color="#c9d1d9")
    ax.set_title(title, color="#c9d1d9")
    ax.tick_params(colors="#c9d1d9")
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.set_facecolor("#0b0e14")
    fig.patch.set_facecolor("#0b0e14")
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return path
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
