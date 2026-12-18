"""Input degradations applied to the clean 16 kHz utterance before the codec."""

import math
from collections.abc import Sequence

import numpy as np
from scipy import signal

SAMPLE_RATE = 16000
BABBLE_TALKERS = 4
DIRECT_TO_REVERB_DB = 5.0
TAIL_DECAY = 6.9
PHONE_BAND = (300.0, 3400.0)


def mean_power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def pink_noise(n: int, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """White noise shaped in the Fourier domain to a 1/f power spectrum, zero mean."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    shaping = np.zeros_like(freqs)
    shaping[1:] = 1.0 / np.sqrt(freqs[1:])
    return np.fft.irfft(spectrum * shaping, n)


def babble_noise(
    n: int, rng: np.random.Generator, pool: Sequence[np.ndarray]
) -> np.ndarray:
    """Sum of 4 pool utterances at random offsets, each scaled to unit power."""
    if len(pool) < BABBLE_TALKERS:
        raise ValueError(f"babble needs at least {BABBLE_TALKERS} other utterances")
    total = np.zeros(n)
    for i in rng.choice(len(pool), size=BABBLE_TALKERS, replace=False):
        source = np.asarray(pool[i], dtype=np.float64)
        offset = int(rng.integers(0, len(source)))
        excerpt = np.take(source, np.arange(offset, offset + n), mode="wrap")
        power = mean_power(excerpt)
        if power == 0.0:
            raise ValueError("a babble source is silent over its excerpt")
        total += excerpt / math.sqrt(power)
    return total


def noise_signal(
    kind: str,
    n: int,
    rng: np.random.Generator,
    pool: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Noise of n samples: white, pink, or babble from the pool of other utterances."""
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "pink":
        return pink_noise(n, rng)
    if kind == "babble":
        return babble_noise(n, rng, pool if pool is not None else ())
    raise ValueError(f"unknown noise kind {kind!r}")


def add_noise(
    x: np.ndarray,
    snr_db: float,
    kind: str,
    rng: np.random.Generator,
    pool: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Add noise so that clean power over noise power is exactly snr_db."""
    clean = np.asarray(x)
    clean_power = mean_power(clean)
    if clean_power == 0.0:
        raise ValueError("cannot set a signal to noise ratio on a silent signal")
    noise = noise_signal(kind, len(clean), rng, pool)
    gain = math.sqrt(clean_power / (10 ** (snr_db / 10) * mean_power(noise)))
    return (clean.astype(np.float64) + gain * noise).astype(clean.dtype)


def impulse_response(
    rt60: float, rng: np.random.Generator, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Unit direct path, then a Gaussian tail 1.5 * rt60 s long at 5 dB below it."""
    n_tail = round(1.5 * rt60 * sr)
    if n_tail < 1:
        raise ValueError(f"rt60 {rt60} s leaves no tail at {sr} Hz")
    t = np.arange(1, n_tail + 1) / sr
    tail = rng.standard_normal(n_tail) * np.exp(-TAIL_DECAY * t / rt60)
    tail *= math.sqrt(10 ** (-DIRECT_TO_REVERB_DB / 10) / np.sum(tail**2))
    return np.concatenate(([1.0], tail))


def reverb(
    x: np.ndarray, rt60: float, rng: np.random.Generator, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Convolve with a synthetic room response, cut to the input length, keep RMS."""
    dry = np.asarray(x)
    wet = signal.fftconvolve(dry.astype(np.float64), impulse_response(rt60, rng, sr))
    wet = wet[: len(dry)]
    wet_power = mean_power(wet)
    if wet_power > 0.0:
        wet = wet * math.sqrt(mean_power(dry) / wet_power)
    return wet.astype(dry.dtype)


def telephone(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Zero-phase Butterworth band-pass of order 4 from 300 to 3400 Hz."""
    sos = signal.butter(4, PHONE_BAND, btype="bandpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))
    return filtered.astype(np.asarray(x).dtype)
