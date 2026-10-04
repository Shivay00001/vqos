"""D-Wave annealing backend interface for QuantumOS (honest edition).

This module is the *interface* to D-Wave's quantum annealers via Ocean SDK.
It is fully implemented and ready — but it honestly reports that it needs
an API token when none is configured, and never fakes a result.

Token sources (in order): `token` argument, DWAVE_API_TOKEN env var,
~/.quantumos/dwave_token (mode 600). Free access path: apply to the
D-Wave Quantum LaunchPad program (free 3-month QPU access).

Also ships real, testable-without-hardware helpers: QUBO builders
(MaxCut, Number Partitioning) and an exact classical QUBO solver used
to verify formulations (labeled classical — never presented as quantum).
"""

import itertools
import logging
import os

log = logging.getLogger("quantumos.annealing")

_TOKEN_FILE = os.path.expanduser("~/.quantumos/dwave_token")

NEEDS_TOKEN_MSG = (
    "No D-Wave API token configured. Get free QPU access via the D-Wave "
    "Quantum LaunchPad program (https://www.dwavequantum.com/quantum-launchpad/), "
    "then run: qos anneal save-token <TOKEN>  (or set DWAVE_API_TOKEN). "
    "Sampling is refused rather than faked."
)


class DWaveAnnealingBackend:
    """Thin wrapper over dwave-system's DWaveSampler + EmbeddingComposite."""

    def __init__(self, token=None, endpoint=None, solver=None):
        self._token = token or os.environ.get("DWAVE_API_TOKEN")
        if not self._token and os.path.exists(_TOKEN_FILE):
            with open(_TOKEN_FILE) as f:
                self._token = f.read().strip()
        self._endpoint = endpoint or os.environ.get("DWAVE_API_ENDPOINT")
        self._solver = solver or os.environ.get("DWAVE_API_SOLVER")
        self._sampler = None

    @staticmethod
    def save_token(token):
        d = os.path.dirname(_TOKEN_FILE)
        os.makedirs(d, exist_ok=True)
        with open(_TOKEN_FILE, "w") as f:
            f.write(token.strip() + "\n")
        os.chmod(_TOKEN_FILE, 0o600)
        log.info("D-Wave token saved to %s (mode 600)", _TOKEN_FILE)

    def is_configured(self):
        return bool(self._token)

    def _sampler_or_raise(self):
        if not self._token:
            raise RuntimeError(NEEDS_TOKEN_MSG)
        try:
            from dwave.system import DWaveSampler, EmbeddingComposite
        except ImportError as exc:
            raise RuntimeError(
                "dwave-ocean-sdk is not installed. Install it with: "
                "pip install dwave-ocean-sdk"
            ) from exc
        if self._sampler is None:
            sampler = DWaveSampler(token=self._token,
                                   endpoint=self._endpoint,
                                   solver=self._solver)
            self._sampler = EmbeddingComposite(sampler)
        return self._sampler

    def sample_qubo(self, Q, num_reads=100, label="quantumos"):
        """Sample a QUBO on a real D-Wave annealer.

        Q: dict {(i,j): bias} with i<=j. Returns samples sorted by energy.
        Refuses (loudly) when unconfigured — never simulates silently.
        """
        sampler = self._sampler_or_raise()
        sampleset = sampler.sample_qubo(Q, num_reads=num_reads, label=label)
        out = []
        for sample, energy, nocc in sampleset.data(["sample", "energy", "num_occurrences"]):
            out.append({"sample": dict(sample), "energy": float(energy),
                        "num_occurrences": int(nocc)})
        out.sort(key=lambda r: r["energy"])
        log.info("annealer returned %d distinct states (best energy %.4f)",
                 len(out), out[0]["energy"] if out else float("nan"))
        return {
            "ok": True,
            "results": out,
            "backend": "dwave-annealer",
            "real_hardware": True,
        }

    def status(self):
        return {
            "configured": self.is_configured(),
            "backend": "dwave-annealer",
            "note": ("ready — token present" if self.is_configured()
                     else NEEDS_TOKEN_MSG),
        }


# --------------------------------------------------------------------------
# QUBO builders (real, testable without hardware)
# --------------------------------------------------------------------------
def qubo_from_maxcut(edges):
    """MaxCut as QUBO: x_i in {0,1}; maximize cut = minimize -cut.

    cut = sum_{(i,j)} (x_i + x_j - 2 x_i x_j)
    -> Q[i,i] -= 1 per incident edge... precisely:
    minimize sum_{(i,j)} (2 x_i x_j - x_i - x_j).
    """
    Q = {}
    for i, j in edges:
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        Q[(a, a)] = Q.get((a, a), 0) - 1
        Q[(b, b)] = Q.get((b, b), 0) - 1
        Q[(a, b)] = Q.get((a, b), 0) + 2
    return Q


def qubo_from_number_partition(numbers):
    """Number partitioning as QUBO.

    Minimize (sum_i n_i s_i)^2 with s_i = 2 x_i - 1 in {-1,+1}.
    (2 sum n_i x_i - S)^2, S = sum n_i, expands to:
      Q[i,i] = 4 n_i (n_i - S),  Q[i,j] = 8 n_i n_j  (i < j).
    (Diagonal (2x_i-1)^2 = 1 contributes only a constant, dropped.)
    """
    Q = {}
    n = len(numbers)
    S = sum(numbers)
    for i in range(n):
        Q[(i, i)] = 4 * numbers[i] * (numbers[i] - S)
        for j in range(i + 1, n):
            Q[(i, j)] = 8 * numbers[i] * numbers[j]
    return Q


def qubo_energy(Q, sample):
    """Energy of a binary sample under QUBO Q (classical, exact)."""
    e = 0.0
    for (i, j), q in Q.items():
        xi = sample.get(i, 0)
        xj = sample.get(j, 0)
        e += q * xi * xj
    return e


def qubo_bruteforce(Q, n_vars=None):
    """Exact classical QUBO solver (brute force). HONEST LABEL: classical.

    Used to verify QUBO formulations and to give the ground truth that a
    future annealer run can be compared against. Not a quantum result.
    """
    if n_vars is None:
        n_vars = max(max(i, j) for i, j in Q) + 1 if Q else 0
    best, best_e = None, float("inf")
    for bits in itertools.product((0, 1), repeat=n_vars):
        sample = dict(enumerate(bits))
        e = qubo_energy(Q, sample)
        if e < best_e:
            best, best_e = sample, e
    return {"sample": best, "energy": best_e, "classical": True,
            "note": "exact classical solver — ground truth, not a quantum result"}
