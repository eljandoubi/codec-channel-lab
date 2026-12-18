"""Quality metrics, with nan and a warning when a score is undefined, and bootstraps."""

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pesq
import torch
from pystoi import stoi
from scipy import signal

SAMPLE_RATE = 16000
UTMOS_REPO = "tarepan/SpeechMOS:v1.2.0"
UTMOS_MODEL = "utmos22_strong"
STOI_TOO_SHORT = "Not enough STFT frames"


class UndefinedMetricWarning(UserWarning):
    """A score could not be computed and nan was returned."""


def undefined(reason: str) -> float:
    """Warn with the reason and return nan."""
    warnings.warn(reason, UndefinedMetricWarning, stacklevel=3)
    return float("nan")


def check_same_shape(ref: np.ndarray, deg: np.ndarray) -> None:
    if np.shape(ref) != np.shape(deg):
        raise ValueError(f"shapes differ: {np.shape(ref)} and {np.shape(deg)}")


def si_sdr(ref: np.ndarray, deg: np.ndarray) -> float:
    """Scale-invariant SDR in dB; inf for an exact copy up to scale, nan on silence."""
    check_same_shape(ref, deg)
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


def silent_pair(ref: np.ndarray, deg: np.ndarray, name: str) -> float | None:
    """nan with a reason if a signal is silent, else None; the shapes must agree."""
    check_same_shape(ref, deg)
    if not np.any(ref):
        return undefined(f"{name} is undefined: the reference is silent")
    if not np.any(deg):
        return undefined(f"{name} is undefined: the degraded signal is silent")
    return None


def alignment_lag(ref: np.ndarray, deg: np.ndarray) -> int:
    """Delay in samples of deg after ref at the highest cross-correlation."""
    check_same_shape(ref, deg)
    r = np.asarray(ref, dtype=np.float64)
    d = np.asarray(deg, dtype=np.float64)
    if not r.any() or not d.any():
        raise ValueError("cannot align a silent signal")
    correlation = signal.correlate(d, r, mode="full", method="fft")
    return int(signal.correlation_lags(len(d), len(r))[np.argmax(correlation)])


def pesq_wb(ref: np.ndarray, deg: np.ndarray) -> float:
    """Wideband PESQ of 16 kHz signals; nan with a reason if it cannot score."""
    problem = silent_pair(ref, deg, "PESQ")
    if problem is not None:
        return problem
    try:
        return float(pesq.pesq(SAMPLE_RATE, ref, deg, "wb"))
    except pesq.PesqError as error:
        reason = error.args[0]
        if isinstance(reason, bytes):
            reason = reason.decode(errors="replace")
        return undefined(f"PESQ is undefined: {reason}")


def stoi_score(ref: np.ndarray, deg: np.ndarray) -> float:
    """STOI of 16 kHz signals; nan with a reason if too few frames of speech."""
    problem = silent_pair(ref, deg, "STOI")
    if problem is not None:
        return problem
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        score = float(stoi(ref, deg, SAMPLE_RATE))
    for item in caught:
        if STOI_TOO_SHORT in str(item.message):
            return undefined("STOI is undefined: too few frames of speech to score")
        warnings.warn(item.message, item.category, stacklevel=2)
    return score


def load_utmos() -> Callable | None:
    """The UTMOS predictor from the hub, or None when it cannot be loaded."""
    try:
        return torch.hub.load(UTMOS_REPO, UTMOS_MODEL, trust_repo=True)
    except (OSError, RuntimeError, ImportError) as error:
        warnings.warn(
            f"UTMOS is not available: {type(error).__name__}",
            UndefinedMetricWarning,
            stacklevel=2,
        )
        return None


def utmos(
    wavs: Sequence[np.ndarray], predictor: Callable | None = None
) -> list[float] | None:
    """UTMOS of each 16 kHz waveform, scored one by one; None without a predictor."""
    predictor = predictor if predictor is not None else load_utmos()
    if predictor is None:
        return None
    scores = []
    with torch.inference_mode():
        for wav in wavs:
            wave = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
            scores.append(float(predictor(wave, SAMPLE_RATE).reshape(-1)[0]))
    return scores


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
