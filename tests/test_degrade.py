import math

import numpy as np
import pytest
from scipy import signal

from codec_channel.degrade import (
    add_noise,
    babble_noise,
    impulse_response,
    noise_signal,
    reverb,
    telephone,
)
from codec_channel.synthetic import voice_like

SR = 16000


def snr_db(clean, noisy):
    clean = clean.astype(np.float64)
    noise = noisy.astype(np.float64) - clean
    return 10 * math.log10(np.mean(clean**2) / np.mean(noise**2))


def loglog_slope(x, low=100.0, high=7000.0):
    freqs, psd = signal.welch(x, fs=SR, nperseg=4096)
    keep = (freqs >= low) & (freqs <= high)
    return np.polyfit(np.log10(freqs[keep]), np.log10(psd[keep]), 1)[0]


def tone_gain(freq, seconds=2.0):
    """Amplitude gain of the telephone filter on a unit sine, edges excluded."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.sin(2 * np.pi * freq * t)
    y = telephone(x)
    mid = slice(SR // 2, -SR // 2)
    return math.sqrt(2 * np.mean(y[mid] ** 2))


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(10)
    return [voice_like(int(SR * s), rng) for s in (1.0, 2.5, 4.0, 6.0, 3.0, 5.0)]


@pytest.fixture(scope="module")
def speech():
    return voice_like(2 * SR, np.random.default_rng(11)).astype(np.float64)


@pytest.mark.parametrize("kind", ["white", "pink", "babble"])
@pytest.mark.parametrize("target", [20.0, 10.0, 0.0, -5.0])
def test_the_added_noise_has_exactly_the_requested_snr(kind, target, speech, pool):
    noisy = add_noise(speech, target, kind, np.random.default_rng(1), pool)
    assert abs(snr_db(speech, noisy) - target) < 1e-6


def test_float32_input_keeps_its_dtype_and_the_snr_to_rounding_error(speech, pool):
    clean = speech.astype(np.float32)
    noisy = add_noise(clean, 10.0, "white", np.random.default_rng(2), pool)
    assert noisy.dtype == np.float32
    assert abs(snr_db(clean, noisy) - 10.0) < 1e-3


def test_noise_is_repeatable_from_the_generator_state(speech, pool):
    a = add_noise(speech, 5.0, "babble", np.random.default_rng(3), pool)
    b = add_noise(speech, 5.0, "babble", np.random.default_rng(3), pool)
    c = add_noise(speech, 5.0, "babble", np.random.default_rng(4), pool)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_pink_noise_falls_as_one_over_f_and_white_noise_is_flat(speech):
    n = 2**18
    pink = noise_signal("pink", n, np.random.default_rng(5))
    white = noise_signal("white", n, np.random.default_rng(6))
    # power proportional to 1/f is a slope of -1 in log-log coordinates
    assert abs(loglog_slope(pink) + 1.0) < 0.05
    assert abs(loglog_slope(white)) < 0.05
    assert abs(pink.mean()) < 0.05 * pink.std()


def test_the_pink_noise_of_add_noise_has_the_same_slope():
    clean = voice_like(2**18, np.random.default_rng(7)).astype(np.float64)
    added = add_noise(clean, 10.0, "pink", np.random.default_rng(8)) - clean
    assert abs(loglog_slope(added) + 1.0) < 0.05


def test_babble_sums_four_distinct_sources_each_scaled_to_unit_power():
    # constant sources of other signs and sizes: unit power makes them +1 or -1
    sources = [3 * np.ones(50), 5 * np.ones(70), 7 * np.ones(30), -2 * np.ones(40)]
    for seed in range(5):
        out = babble_noise(300, np.random.default_rng(seed), sources)
        assert np.array_equal(out, np.full(300, 2.0))


def test_babble_power_is_four_unit_sources_whatever_their_level():
    rng = np.random.default_rng(12)
    levels = (0.01, 0.1, 1.0, 3.0, 0.5, 0.05)
    sources = [g * rng.standard_normal(20000) for g in levels]
    out = babble_noise(20000, np.random.default_rng(13), sources)
    assert abs(np.mean(out**2) - 4.0) < 0.2


def test_noise_needs_a_valid_kind_a_big_enough_pool_and_a_non_silent_signal(speech):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least 4"):
        add_noise(speech, 0.0, "babble", rng, [speech] * 3)
    with pytest.raises(ValueError, match="at least 4"):
        add_noise(speech, 0.0, "babble", rng)
    with pytest.raises(ValueError, match="unknown noise kind"):
        add_noise(speech, 0.0, "brown", rng)
    with pytest.raises(ValueError, match="silent signal"):
        add_noise(np.zeros(100), 0.0, "white", rng)
    with pytest.raises(ValueError, match="silent over"):
        babble_noise(10, rng, [np.zeros(20)] * 4)


def test_impulse_response_has_a_unit_direct_path_and_a_tail_5_db_below():
    ir = impulse_response(0.3, np.random.default_rng(0))
    assert len(ir) == 1 + round(1.5 * 0.3 * SR)
    assert ir[0] == 1.0
    ratio_db = 10 * math.log10(ir[0] ** 2 / np.sum(ir[1:] ** 2))
    assert abs(ratio_db - 5.0) < 1e-9


def test_impulse_response_tail_decays_as_exp_minus_6_9_t_over_rt60():
    rt60 = 0.6
    ir = impulse_response(rt60, np.random.default_rng(1))
    t = np.arange(1, len(ir)) / SR
    envelope = np.exp(-6.9 * t / rt60)
    third = len(t) // 3
    raw = ir[1:] ** 2
    assert raw[-third:].sum() < 1e-3 * raw[:third].sum()
    flat = (ir[1:] / envelope) ** 2
    assert abs(flat[-third:].mean() / flat[:third].mean() - 1.0) < 0.12


def test_impulse_response_rejects_a_time_too_short_for_one_tail_sample():
    with pytest.raises(ValueError, match="no tail"):
        impulse_response(1e-5, np.random.default_rng(0))


def test_reverb_keeps_length_and_rms_and_adds_no_delay(speech):
    for n in (len(speech), 15999):
        out = reverb(speech[:n], 0.3, np.random.default_rng(2))
        assert out.shape == (n,)
        assert math.sqrt(np.mean(out**2)) == pytest.approx(
            math.sqrt(np.mean(speech[:n] ** 2)), rel=1e-9
        )
    noise = np.random.default_rng(3).standard_normal(4000)
    out = reverb(noise, 0.3, np.random.default_rng(2))
    lags = signal.correlation_lags(len(noise), len(out))
    assert lags[np.argmax(signal.correlate(noise, out))] == 0


def test_reverb_of_an_impulse_is_the_scaled_impulse_response():
    rt60, n = 0.3, 3000
    impulse = np.zeros(n)
    impulse[0] = 1.0
    out = reverb(impulse, rt60, np.random.default_rng(4))
    ir = impulse_response(rt60, np.random.default_rng(4))
    assert np.allclose(out / out[0], ir[:n])


def test_reverb_of_silence_is_silence():
    out = reverb(np.zeros(1000), 0.3, np.random.default_rng(0))
    assert out.shape == (1000,)
    assert not out.any()


def test_telephone_passes_the_band_halves_the_edges_and_rejects_the_rest():
    # The gain of a Butterworth filter is 1/sqrt(2) at an edge; the forward and
    # backward passes multiply the gain by itself, which gives 0.5 at 300 and 3400 Hz.
    assert tone_gain(1000) == pytest.approx(1.0, abs=0.01)
    assert tone_gain(300) == pytest.approx(0.5, abs=0.03)
    assert tone_gain(3400) == pytest.approx(0.5, abs=0.03)
    # hand calculation of the order-4 prototype: over 60 dB down at 100 Hz and 6 kHz
    assert tone_gain(100) < 1e-3
    assert tone_gain(6000) < 1e-3


def test_telephone_is_zero_phase_and_keeps_length_and_dtype():
    t = np.arange(2 * SR) / SR
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = telephone(x)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    mid = slice(SR // 2, -SR // 2)
    assert np.max(np.abs(y[mid] - x[mid])) < 0.02
    assert telephone(x[:15999]).shape == (15999,)
