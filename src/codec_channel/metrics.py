"""Quality metrics, with nan and a warning when a score is undefined, and bootstraps."""

import warnings
from dataclasses import dataclass

import numpy as np


class UndefinedMetricWarning(UserWarning):
    """A score could not be computed and nan was returned."""


def undefined(reason: str) -> float:
    """Warn with the reason and return nan."""
    warnings.warn(reason, UndefinedMetricWarning, stacklevel=3)
    return float("nan")


def si_sdr(ref: np.ndarray, deg: np.ndarray) -> float:
    """Scale-invariant SDR in dB; inf for an exact copy up to scale, nan on silence."""
    if np.shape(ref) != np.shape(deg):
        raise ValueError(f"shapes differ: {np.shape(ref)} and {np.shape(deg)}")
    s = np.asarray(ref, dtype=np.float64)
    s_hat = np.asarray(deg, dtype=np.float64)
    s = s - s.mean()
    s_hat = s_hat - s_hat.mean()
    ref_energy = float(s @ s)
    if ref_energy == 0.0:
        return undefined("SI-SDR is undefined: the reference is silent")
    if not s_hat.any():
        return undefined("SI-SDR is undefined: the degraded signal is silent")
    target = (float(s_hat @ s) / ref_energy) * s
    noise = s_hat - target
    noise_energy = float(noise @ noise)
    target_energy = float(target @ target)
    if noise_energy == 0.0:
        return float("inf")
    if target_energy == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(target_energy / noise_energy))


@dataclass(frozen=True)
class BootstrapResult:
    mean: float
    low: float
    high: float
    n_groups: int
    n_items: int


def group_replicates(
    values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int
) -> np.ndarray:
    """Means of n_boot resamples that draw whole groups with replacement."""
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(
        0, len(counts), size=(n_boot, len(counts))
    )
    return sums[draws].sum(axis=1) / counts[draws].sum(axis=1)


def group_bootstrap_mean(
    values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> BootstrapResult:
    """Mean with a 95 percent percentile interval from resampling whole groups."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    if values.shape != groups.shape:
        raise ValueError(f"{values.shape} values but {groups.shape} group labels")
    keep = ~np.isnan(values)
    values, groups = values[keep], groups[keep]
    if values.size == 0:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), 0, 0)
    replicates = group_replicates(values, groups, n_boot, seed)
    low, high = np.percentile(replicates, [2.5, 97.5])
    return BootstrapResult(
        float(values.mean()),
        float(low),
        float(high),
        len(np.unique(groups)),
        values.size,
    )


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> BootstrapResult:
    """Mean of a - b over the pairs without nan, bootstrapped by group."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"{a.shape} and {b.shape} cannot be paired")
    return group_bootstrap_mean(a - b, groups, n_boot, seed)
