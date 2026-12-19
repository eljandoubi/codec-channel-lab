"""Cost of a codec: parameters, multiply-accumulates per second, real-time factor."""

import argparse
import copy
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from encodec import EncodecModel
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from codec_channel.codecs import (
    PACKET_SECONDS,
    SAMPLE_RATE,
    WEIGHT_SOURCES,
    EncodecCodec,
    OpusCodec,
    OpusUnavailable,
    choose_device,
    get_encodec,
    state_dict_sha256,
)
from codec_channel.conditions import CONDITIONS
from codec_channel.records import run_record, write_json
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
    model: EncodecModel, seconds: float = COUNT_SECONDS, n_q: int | None = None
) -> float:
    """GMAC per second of the encoder network, or of the whole encode call at n_q."""
    wav = torch.zeros(1, 1, round(seconds * model.sample_rate))
    local = copy.deepcopy(model).cpu()
    if n_q is None:
        return count_macs(local.encoder, wav) / seconds / 1e9
    # the whole call adds the nearest-entry search of every frame and codebook
    local.set_target_bandwidth(n_q * local.bits_per_codebook * local.frame_rate / 1000)
    return count_macs(local.encode, wav) / seconds / 1e9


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


def roundtrip_rtf(
    codec: Any,
    seconds: float = COUNT_SECONDS,
    device: str = "cpu",
    threads: int = 1,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> float:
    """Real-time factor of the evaluation path, process() on the clean channel."""
    wav = voice_like(round(seconds * SAMPLE_RATE), np.random.default_rng(0))
    clean = CONDITIONS["clean"]
    return real_time_factor(
        lambda: codec.process(wav, clean, 0),
        seconds,
        device,
        threads,
        repeats,
        warmup,
    )


def encodec_rtf(
    model: EncodecModel,
    n_q: int,
    device: str = "cpu",
    threads: int = 1,
    seconds: float = COUNT_SECONDS,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> dict[str, float]:
    """Real-time factors of the encode call, the decode call and the round trip."""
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
    codec = EncodecCodec(local, n_q, "repeat")
    return {
        "encode": real_time_factor(lambda: local.encode(wav), seconds, **options),
        "decode": real_time_factor(decode, seconds, **options),
        "roundtrip_16k": roundtrip_rtf(codec, seconds, **options),
    }


def opus_rtf(
    codec: OpusCodec,
    seconds: float = COUNT_SECONDS,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> dict[str, float]:
    """Real-time factors of libopus encoding, decoding and the 16 kHz round trip."""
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
        "roundtrip_16k": roundtrip_rtf(codec, seconds, "cpu", 1, repeats, warmup),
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
        "encoder_gmac_per_second": encoder_gmac_per_second(model, seconds, n_q),
        "encoder_network_gmac_per_second": encoder_gmac_per_second(model, seconds),
        "decoder_gmac_per_second": decoder_gmac_per_second(model, seconds),
        "size_mb_fp32": (encoder + decoder + floats) * BYTES_PER_FLOAT / 1e6,
        "counted_seconds": seconds,
    }


def cost_report(
    model: EncodecModel,
    device: str,
    seconds: float = COUNT_SECONDS,
    repeats: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> dict[str, Any]:
    """Cost of the three EnCodec bitrates and the two Opus bitrates, as plain data."""
    timing = {"seconds": seconds, "repeats": repeats, "warmup": warmup}
    rows = {}
    for n_q in (2, 4, 8):
        row = model_cost(model, n_q, seconds)
        row["rtf"] = {"cpu_1_thread": encodec_rtf(model, n_q, "cpu", 1, **timing)}
        if device.startswith("cuda"):
            row["rtf"]["cuda"] = encodec_rtf(model, n_q, device, 1, **timing)
        rows[f"{row['bitrate_kbps']:g}"] = row
    try:
        opus: dict[str, Any] = {}
        for bitrate in (6000, 12000):
            codec = OpusCodec(bitrate)
            opus[f"{bitrate // 1000}"] = {
                **opus_rtf(codec, **timing),
                "encoder_settings": {**codec.settings(), **codec.details()},
            }
    except OpusUnavailable as error:
        opus = {"available": False, "reason": str(error)}
    return {"encodec": rows, "opus": opus}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chan-cost",
        description="Parameters, GMAC per second and real-time factor.",
    )
    parser.add_argument("--out", type=Path, default=Path("results/cost.json"))
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--weights", choices=WEIGHT_SOURCES, default="pretrained")
    parser.add_argument("--seconds", type=float, default=COUNT_SECONDS)
    parser.add_argument("--repeats", type=int, default=TIMED_RUNS)
    parser.add_argument("--warmup", type=int, default=WARMUP_RUNS)
    args = parser.parse_args(argv)
    device = choose_device(args.device)
    model = get_encodec(args.weights, device)
    payload = {
        "run": run_record(device),
        "load_average": os.getloadavg(),
        "weights": args.weights,
        "weights_sha256": state_dict_sha256(model.state_dict()),
        "timing": {
            "seconds": args.seconds,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "cpu_threads": 1,
        },
        **cost_report(model, device, args.seconds, args.repeats, args.warmup),
    }
    write_json(args.out, payload)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
