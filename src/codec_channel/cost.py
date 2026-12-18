"""Cost of a codec: parameters, multiply-accumulates per second, real-time factor."""

import copy
import statistics
import time
from collections.abc import Callable

import numpy as np
import torch
from encodec import EncodecModel
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from codec_channel.codecs import PACKET_SECONDS, SAMPLE_RATE, OpusCodec
from codec_channel.synthetic import voice_like

COUNT_SECONDS = 5.0
WARMUP_RUNS = 2
TIMED_RUNS = 5
BYTES_PER_FLOAT = 4


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def codebook_floats(model: EncodecModel, n_q: int) -> int:
    """Floats stored in the first n_q codebooks: n_q * entries * dimension."""
    return n_q * model.quantizer.bins * model.quantizer.dimension


def count_macs(fn: Callable[..., object], *args: torch.Tensor) -> int:
    """Multiply-accumulates of one call, convolutions and matrix products only."""
    with (
        torch.backends.mkldnn.flags(enabled=False),
        torch.inference_mode(),
        FlopCounterMode(display=False) as counter,
    ):
        fn(*args)
    return counter.get_total_flops() // 2


def encoder_gmac_per_second(
    model: EncodecModel, seconds: float = COUNT_SECONDS
) -> float:
    """GMAC the encoder needs per second of audio, counted on a CPU copy."""
    wav = torch.zeros(1, 1, round(seconds * model.sample_rate))
    return count_macs(copy.deepcopy(model.encoder).cpu(), wav) / seconds / 1e9


def decoder_gmac_per_second(
    model: EncodecModel, seconds: float = COUNT_SECONDS
) -> float:
    """GMAC the decoder needs per second of audio, counted on a CPU copy."""
    emb = torch.zeros(1, model.quantizer.dimension, round(seconds * model.frame_rate))
    return count_macs(copy.deepcopy(model.decoder).cpu(), emb) / seconds / 1e9


def real_time_factor(
    fn: Callable[[], object],
    audio_seconds: float,
    device: str = "cpu",
    threads: int = 1,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Median processing time of fn per second of audio, after warm-up calls."""
    if repeats < 1:
        raise ValueError("at least one timed run is needed")
    on_cuda = device.startswith("cuda")
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    durations = []
    try:
        with torch.inference_mode():
            for run in range(warmup + repeats):
                if on_cuda:
                    torch.cuda.synchronize()
                start = clock()
                fn()
                if on_cuda:
                    torch.cuda.synchronize()
                if run >= warmup:
                    durations.append(clock() - start)
    finally:
        torch.set_num_threads(previous)
    return statistics.median(durations) / audio_seconds


def encodec_rtf(
    model: EncodecModel,
    n_q: int,
    device: str = "cpu",
    threads: int = 1,
    seconds: float = COUNT_SECONDS,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> dict[str, float]:
    """Real-time factors of encoding and of decoding with a copy of the model."""
    local = copy.deepcopy(model).to(device).eval()
    local.set_target_bandwidth(n_q * local.bits_per_codebook * local.frame_rate / 1000)
    wav = torch.randn(1, 1, round(seconds * local.sample_rate), device=device) * 0.1
    with torch.inference_mode():
        ((codes, _),) = local.encode(wav)
    stream = codes.transpose(0, 1)

    def decode() -> torch.Tensor:
        return local.decoder(local.quantizer.decode(stream))

    options = {
        "device": device,
        "threads": threads,
        "repeats": repeats,
        "warmup": warmup,
    }
    return {
        "encode": real_time_factor(lambda: local.encode(wav), seconds, **options),
        "decode": real_time_factor(decode, seconds, **options),
    }


def opus_rtf(
    codec: OpusCodec,
    seconds: float = COUNT_SECONDS,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> dict[str, float]:
    """Real-time factors of libopus encoding and decoding, on one thread."""
    wav = voice_like(round(seconds * SAMPLE_RATE), np.random.default_rng(0))
    pcm = np.round(wav * 32768).astype(np.int16)
    size = round(PACKET_SECONDS * SAMPLE_RATE)
    blocks = [pcm[i : i + size].tobytes() for i in range(0, len(pcm) - size + 1, size)]
    encoder = codec.new_encoder()
    decoder = codec.lib.Decoder(SAMPLE_RATE, 1)
    packets = [encoder.encode(block, size) for block in blocks]
    return {
        "encode": real_time_factor(
            lambda: [encoder.encode(b, size) for b in blocks],
            seconds,
            "cpu",
            1,
            repeats,
            warmup,
        ),
        "decode": real_time_factor(
            lambda: [decoder.decode(p, size) for p in packets],
            seconds,
            "cpu",
            1,
            repeats,
            warmup,
        ),
    }


def model_cost(model: EncodecModel, n_q: int, seconds: float = COUNT_SECONDS) -> dict:
    """Parameters, stored floats, GMAC per second and fp32 size at n_q codebooks."""
    encoder, decoder = count_parameters(model.encoder), count_parameters(model.decoder)
    floats = codebook_floats(model, n_q)
    return {
        "n_q": n_q,
        "bitrate_kbps": n_q * model.bits_per_codebook * model.frame_rate / 1000,
        "encoder_parameters": encoder,
        "decoder_parameters": decoder,
        "quantizer_parameters": count_parameters(model.quantizer),
        "codebook_floats": floats,
        "encoder_gmac_per_second": encoder_gmac_per_second(model, seconds),
        "decoder_gmac_per_second": decoder_gmac_per_second(model, seconds),
        "size_mb_fp32": (encoder + decoder + floats) * BYTES_PER_FLOAT / 1e6,
        "counted_seconds": seconds,
    }
