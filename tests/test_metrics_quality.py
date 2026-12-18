import math

import numpy as np
import pytest
import torch

from codec_channel.degrade import add_noise
from codec_channel.metrics import (
    UndefinedMetricWarning,
    load_utmos,
    pesq_wb,
    stoi_score,
    utmos,
)
from codec_channel.synthetic import voice_like


@pytest.fixture(scope="module")
def clean():
    return voice_like(3 * 16000, np.random.default_rng(0))


def noisy(clean, snr_db):
    return add_noise(clean, snr_db, "white", np.random.default_rng(1))


def test_identical_signals_score_the_maximum_pesq_and_stoi(clean):
    # the PESQ library gives 4.64 for identical wideband signals, STOI gives 1
    assert pesq_wb(clean, clean) == pytest.approx(4.64, abs=0.01)
    assert stoi_score(clean, clean) == pytest.approx(1.0, abs=1e-6)


def test_heavy_noise_scores_lower_and_more_noise_scores_lower_still(clean):
    pesq_scores = {snr: pesq_wb(clean, noisy(clean, snr)) for snr in (20, 0)}
    stoi_scores = {snr: stoi_score(clean, noisy(clean, snr)) for snr in (20, 0)}
    assert pesq_scores[0] < pesq_wb(clean, clean) - 1.0
    assert stoi_scores[0] < 1.0 - 0.1
    assert pesq_scores[20] > pesq_scores[0]
    assert stoi_scores[20] > stoi_scores[0]


@pytest.mark.parametrize("metric", [pesq_wb, stoi_score])
def test_silence_gives_nan_and_says_which_signal_is_silent(metric, clean):
    with pytest.warns(UndefinedMetricWarning, match="degraded signal is silent"):
        assert math.isnan(metric(clean, np.zeros_like(clean)))
    with pytest.warns(UndefinedMetricWarning, match="reference is silent"):
        assert math.isnan(metric(np.zeros_like(clean), clean))


@pytest.mark.parametrize("metric", [pesq_wb, stoi_score])
def test_signals_of_different_lengths_are_an_error_not_a_nan(metric, clean):
    with pytest.raises(ValueError, match="shapes differ"):
        metric(clean, clean[:-1])


def test_a_clip_too_short_for_pesq_gives_nan_with_the_library_reason(clean):
    with pytest.warns(UndefinedMetricWarning, match=r"at least 1/4 of a second"):
        assert math.isnan(pesq_wb(clean[:1000], clean[:1000]))


def test_a_clip_with_too_few_frames_for_stoi_gives_nan_not_the_library_1e_minus_5(
    clean,
):
    with pytest.warns(UndefinedMetricWarning, match="too few frames"):
        assert math.isnan(stoi_score(clean[:1000], clean[:1000]))


class FakePredictor:
    """Stands in for the hub model: the mean absolute value of each waveform."""

    def __init__(self):
        self.calls = []

    def __call__(self, wave, sr):
        self.calls.append((tuple(wave.shape), sr))
        return wave.abs().mean(dim=-1)


def test_utmos_scores_each_waveform_at_16k_through_the_hub_model(monkeypatch):
    predictor = FakePredictor()
    loaded = []

    def fake_load(repo, model, **kwargs):
        loaded.append((repo, model, kwargs))
        return predictor

    monkeypatch.setattr(torch.hub, "load", fake_load)
    scores = utmos([np.full(1600, 0.25), np.full(800, -0.5)])
    assert scores == [0.25, 0.5]
    assert loaded == [
        ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", {"trust_repo": True})
    ]
    assert predictor.calls == [((1, 1600), 16000), ((1, 800), 16000)]


def test_a_given_predictor_is_used_without_touching_the_hub(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the hub must not be called")

    monkeypatch.setattr(torch.hub, "load", refuse)
    assert utmos([np.full(100, 0.1)], predictor=FakePredictor()) == [pytest.approx(0.1)]


@pytest.mark.parametrize("error", [OSError, RuntimeError, ImportError])
def test_an_unreachable_hub_gives_none_with_a_warning(monkeypatch, error):
    def unreachable(*args, **kwargs):
        raise error("no route")

    monkeypatch.setattr(torch.hub, "load", unreachable)
    with pytest.warns(UndefinedMetricWarning, match="UTMOS is not available"):
        assert load_utmos() is None
    with pytest.warns(UndefinedMetricWarning, match="UTMOS is not available"):
        assert utmos([np.zeros(10)]) is None
