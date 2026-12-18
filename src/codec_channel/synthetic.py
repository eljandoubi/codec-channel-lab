"""Synthetic audio for tests, smoke data and random-model set-up."""

import numpy as np


def voice_like(n_samples: int, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Harmonic signal with a moving pitch and a syllable gain, peak 0.5, float32."""
    t = np.arange(n_samples) / sr
    f0 = rng.uniform(100.0, 200.0)
    drift_rate = rng.uniform(0.3, 0.9)
    drift = 0.15 * np.sin(2 * np.pi * drift_rate * t + rng.uniform(0, 2 * np.pi))
    pitch = f0 * (1.0 + drift)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    n_harmonics = int(0.45 * sr / (1.15 * f0))
    x = np.zeros(n_samples)
    for k in range(1, n_harmonics + 1):
        x += np.sin(k * phase + rng.uniform(0, 2 * np.pi)) / k
    syllable_rate = rng.uniform(2.5, 4.5)
    gain = 0.5 + 0.5 * np.sin(2 * np.pi * syllable_rate * t + rng.uniform(0, 2 * np.pi))
    x = x * gain**1.5 + 0.002 * rng.standard_normal(n_samples)
    return (0.5 * x / np.abs(x).max()).astype(np.float32)
