"""Training loss: multi-resolution STFT plus waveform L1 against a teacher signal."""

import torch

FFT_SIZES = (512, 1024, 2048)
LOSS_WEIGHTS = {"stft": 1.0, "waveform_l1": 1.0}
MAGNITUDE_FLOOR = 1e-7


def magnitude(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    """STFT magnitude of (B, T) signals: Hann window, hop n_fft // 4, floored."""
    spectrum = torch.stft(
        x,
        n_fft,
        hop_length=n_fft // 4,
        window=torch.hann_window(n_fft, device=x.device, dtype=x.dtype),
        return_complex=True,
    )
    return (spectrum.real**2 + spectrum.imag**2).clamp(min=MAGNITUDE_FLOOR).sqrt()


def loss_parts(student: torch.Tensor, teacher: torch.Tensor) -> dict[str, torch.Tensor]:
    """Spectral convergence, log-magnitude L1 and waveform L1, averaged over items."""
    if student.shape != teacher.shape:
        raise ValueError(
            f"shapes differ: {tuple(student.shape)}, {tuple(teacher.shape)}"
        )
    s, t = student.reshape(len(student), -1), teacher.reshape(len(teacher), -1)
    convergence = torch.zeros(len(s), device=s.device, dtype=s.dtype)
    log_magnitude = torch.zeros_like(convergence)
    for n_fft in FFT_SIZES:
        s_mag, t_mag = magnitude(s, n_fft), magnitude(t, n_fft)
        diff = torch.linalg.vector_norm(t_mag - s_mag, dim=(-2, -1))
        convergence = convergence + diff / torch.linalg.vector_norm(t_mag, dim=(-2, -1))
        log_magnitude = log_magnitude + (s_mag.log() - t_mag.log()).abs().mean(
            dim=(-2, -1)
        )
    return {
        "convergence": (convergence / len(FFT_SIZES)).mean(),
        "log_magnitude": (log_magnitude / len(FFT_SIZES)).mean(),
        "waveform_l1": (s - t).abs().mean(),
    }


def total_loss(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """The weighted sum that is minimised: STFT terms and waveform L1."""
    stft = parts["convergence"] + parts["log_magnitude"]
    return (
        LOSS_WEIGHTS["stft"] * stft + LOSS_WEIGHTS["waveform_l1"] * parts["waveform_l1"]
    )
