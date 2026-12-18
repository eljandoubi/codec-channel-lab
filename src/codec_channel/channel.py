"""Packet loss patterns, bit flips and the seeds that make them repeatable."""

import hashlib
import json
import math

import numpy as np

PACKET_SAMPLES_16K = 640


def stable_seed(*parts: str | int | float) -> int:
    """First 8 bytes of the SHA-256 of the JSON-encoded parts, as an integer."""
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def substream(seed: int, name: str) -> np.random.Generator:
    """Generator for one purpose of a seed, independent of the other purposes."""
    return np.random.default_rng(stable_seed(seed, name))


def n_packets(n_samples: int) -> int:
    """Number of 40 ms packets that cover n_samples samples at 16 kHz."""
    return math.ceil(n_samples / PACKET_SAMPLES_16K)


def iid_loss_mask(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of n packets, True where lost, each lost with probability p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"loss probability {p} is outside [0, 1]")
    return rng.random(n) < p


def gilbert_elliott_mask(
    n: int, mean_loss: float, mean_burst: float, rng: np.random.Generator
) -> np.ndarray:
    """Burst loss mask with stationary loss mean_loss and mean burst mean_burst."""
    if not 0.0 <= mean_loss < 1.0:
        raise ValueError(f"mean loss {mean_loss} is outside [0, 1)")
    if mean_burst < 1.0:
        raise ValueError(f"mean burst {mean_burst} is below one packet")
    to_good = 1.0 / mean_burst
    to_bad = to_good * mean_loss / (1.0 - mean_loss)
    if to_bad > 1.0:
        raise ValueError(
            f"mean loss {mean_loss} is too high for bursts of {mean_burst}"
        )
    u = rng.random(n + 1)
    lost = np.empty(n, dtype=bool)
    bad = bool(u[0] < mean_loss)
    for i in range(n):
        lost[i] = bad
        bad = bool(u[i + 1] >= to_good) if bad else bool(u[i + 1] < to_bad)
    return lost
