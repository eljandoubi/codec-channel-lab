import math

import pytest
import torch

from codec_channel.losses import (
    FFT_SIZES,
    LOSS_WEIGHTS,
    MAGNITUDE_FLOOR,
    loss_parts,
    magnitude,
    total_loss,
)


@pytest.fixture(scope="module")
def teacher():
    generator = torch.Generator().manual_seed(0)
    return 0.1 * torch.randn(2, 1, 16000, generator=generator)


def test_the_resolutions_and_weights_are_those_of_the_spec():
    assert FFT_SIZES == (512, 1024, 2048)
    assert LOSS_WEIGHTS == {"stft": 1.0, "waveform_l1": 1.0}


@pytest.mark.parametrize(
    ("n_fft", "bins", "frames"), [(512, 257, 126), (1024, 513, 63), (2048, 1025, 32)]
)
def test_the_hop_is_a_quarter_of_the_window_and_frames_are_centred(
    teacher, n_fft, bins, frames
):
    # frames = 1 + 16000 // (n_fft / 4), bins = n_fft / 2 + 1
    assert magnitude(teacher[:, 0], n_fft).shape == (2, bins, frames)


def test_identical_signals_cost_nothing(teacher):
    parts = loss_parts(teacher.clone(), teacher)
    assert all(value.item() == 0.0 for value in parts.values())
    assert total_loss(parts).item() == 0.0


@pytest.mark.parametrize("gain", [2.0, 0.5])
def test_a_scaled_copy_has_the_loss_that_scaling_implies(teacher, gain):
    # every magnitude is scaled by gain, so log magnitudes differ by |log gain|,
    # the spectral convergence is |gain - 1| and the waveform error |gain - 1| |t|
    assert all(magnitude(teacher[:, 0], n).min() > MAGNITUDE_FLOOR for n in FFT_SIZES)
    parts = loss_parts(gain * teacher, teacher)
    assert parts["convergence"].item() == pytest.approx(abs(gain - 1), rel=1e-4)
    assert parts["log_magnitude"].item() == pytest.approx(abs(math.log(gain)), rel=1e-4)
    expected = abs(gain - 1) * teacher.abs().double().mean().item()
    assert parts["waveform_l1"].item() == pytest.approx(expected, rel=1e-4)


def test_the_waveform_term_of_a_constant_offset_is_the_offset(teacher):
    parts = loss_parts(teacher + 0.25, teacher)
    assert parts["waveform_l1"].item() == pytest.approx(0.25, rel=1e-5)


def test_the_total_adds_the_three_terms_with_weights_one_and_one(teacher):
    parts = loss_parts(1.5 * teacher, teacher)
    expected = sum(value.item() for value in parts.values())
    assert total_loss(parts).item() == pytest.approx(expected, rel=1e-6)


def test_every_term_is_a_mean_over_the_items_of_the_batch(teacher):
    student = teacher * torch.tensor([2.0, 0.5]).reshape(2, 1, 1)
    both = loss_parts(student, teacher)
    singles = [loss_parts(student[i : i + 1], teacher[i : i + 1]) for i in range(2)]
    for name, value in both.items():
        mean = sum(single[name].item() for single in singles) / 2
        assert value.item() == pytest.approx(mean, rel=1e-5)


def test_the_gradient_is_finite_at_identical_signals_and_nonzero_elsewhere(teacher):
    same = teacher.clone().requires_grad_(True)
    total_loss(loss_parts(same, teacher)).backward()
    assert torch.isfinite(same.grad).all()
    other = (teacher * 1.3).requires_grad_(True)
    total_loss(loss_parts(other, teacher)).backward()
    assert torch.isfinite(other.grad).all()
    assert other.grad.abs().sum() > 0


def test_a_silent_student_gives_a_finite_loss(teacher):
    parts = loss_parts(torch.zeros_like(teacher), teacher)
    assert all(torch.isfinite(value) for value in parts.values())
    assert parts["convergence"].item() == pytest.approx(1.0, abs=1e-2)
    assert parts["log_magnitude"].item() > 1.0


def test_signals_of_different_shapes_are_refused(teacher):
    with pytest.raises(ValueError, match="shapes differ"):
        loss_parts(teacher[..., :-1], teacher)
