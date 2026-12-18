import numpy as np

from codec_channel.synthetic import voice_like


def best_pitch_correlation(x: np.ndarray, sr: int = 16000) -> float:
    """Largest normalised autocorrelation at 95 to 230 Hz in the loudest 50 ms."""
    w = int(0.05 * sr)
    energy = np.convolve(x**2, np.ones(w), mode="valid")
    start = int(np.argmax(energy))
    seg = x[start : start + w].astype(np.float64)
    seg = seg - seg.mean()
    r = np.correlate(seg, seg, mode="full")[w - 1 :]
    lags = range(int(sr / 230), int(sr / 95) + 1)
    return max(r[lag] / r[0] for lag in lags)


def test_voice_like_shape_dtype_and_peak():
    x = voice_like(16000, np.random.default_rng(0))
    assert x.shape == (16000,)
    assert x.dtype == np.float32
    assert abs(float(np.abs(x).max()) - 0.5) < 1e-6


def test_voice_like_is_a_function_of_the_generator_state():
    a = voice_like(8000, np.random.default_rng(1))
    b = voice_like(8000, np.random.default_rng(1))
    c = voice_like(8000, np.random.default_rng(2))
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_voice_like_is_harmonic_and_noise_is_not():
    rng = np.random.default_rng(3)
    voice = voice_like(32000, rng)
    noise = rng.standard_normal(32000).astype(np.float32)
    assert best_pitch_correlation(voice) > 0.5
    assert best_pitch_correlation(noise) < 0.3
