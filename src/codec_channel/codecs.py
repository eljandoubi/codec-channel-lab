"""Codecs under test: EnCodec with four receiver modes, and the input itself."""

import hashlib
import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torchaudio.functional as taf
from encodec import EncodecModel
from torch import nn

from codec_channel.channel import PACKET_SAMPLES_16K, n_packets
from codec_channel.conditions import Condition
from codec_channel.synthetic import voice_like

SAMPLE_RATE = 16000
CODEC_RATE = 24000
FRAMES_PER_PACKET = 3
MODES = ("zero", "repeat", "interp", "ft")
WEIGHT_SOURCES = ("pretrained", "random")
PACKET_SECONDS = PACKET_SAMPLES_16K / SAMPLE_RATE
OPUS_COMPLEXITY = 10


@dataclass(frozen=True)
class Processed:
    wav: np.ndarray
    kbps: float | None
    n_packets: int
    n_lost: int


class Codec(Protocol):
    name: str
    bitrate_kbps: float | None

    def process_full(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> Processed: ...

    def process(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray: ...


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """x cut or zero-padded at the end to n samples."""
    return np.pad(x[:n], (0, max(0, n - len(x))))


def lost_frames(packet_mask: np.ndarray, n_frames: int) -> np.ndarray:
    """Frame mask of the lost packets: a packet holds three frames of 13.3 ms."""
    frames = np.repeat(packet_mask, FRAMES_PER_PACKET)
    if len(frames) < n_frames:
        raise ValueError(f"{len(packet_mask)} packets cannot hold {n_frames} frames")
    return frames[:n_frames]


def conceal(emb: torch.Tensor, lost: np.ndarray, mode: str) -> torch.Tensor:
    """Embeddings (B, D, F) with the lost frames replaced as the mode says."""
    n_frames = emb.shape[-1]
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, use one of {list(MODES)}")
    if len(lost) != n_frames:
        raise ValueError(f"{len(lost)} flags for {n_frames} frames")
    if mode in ("zero", "ft"):
        keep = torch.as_tensor(~lost, dtype=emb.dtype, device=emb.device)
        return emb * keep
    index = np.arange(n_frames)
    previous = np.maximum.accumulate(np.where(lost, -1, index))
    padded = torch.cat([torch.zeros_like(emb[..., :1]), emb], dim=-1)
    last = padded[..., previous + 1]
    if mode == "repeat":
        return last
    following = np.minimum.accumulate(np.where(lost, n_frames, index)[::-1])[::-1]
    has_next = following < n_frames
    ahead = padded[..., np.minimum(following, n_frames - 1) + 1]
    span = np.maximum(following - previous, 1)
    weight = np.where(lost & has_next, (index - previous) / span, 0.0)
    weight = torch.as_tensor(weight, dtype=emb.dtype, device=emb.device)
    return (1.0 - weight) * last + weight * ahead


def damage_stream(
    codes: np.ndarray, condition: Condition, seed: int, bits: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Codes (n_q, frames) with the condition's bit errors, and the lost-packet mask."""
    packet_mask = condition.loss_mask(n_packets(n_samples), seed)
    return condition.flip_tokens(codes, bits, seed), packet_mask


class EncodecCodec:
    """EnCodec 24 kHz at n_q codebooks, with a receiver mode for the lost frames."""

    def __init__(
        self,
        model: EncodecModel,
        n_q: int,
        mode: str = "repeat",
        decoder: nn.Module | None = None,
        name: str | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, use one of {list(MODES)}")
        if (mode == "ft") != (decoder is not None):
            raise ValueError("mode ft needs a decoder and the other modes take none")
        kbps = n_q * model.bits_per_codebook * model.frame_rate / 1000
        if kbps not in model.target_bandwidths:
            raise ValueError(
                f"{n_q} codebooks give {kbps} kbps, not in {model.target_bandwidths}"
            )
        self.model = model
        self.n_q = n_q
        self.mode = mode
        self.decoder = decoder if decoder is not None else model.decoder
        self.bitrate_kbps = kbps
        self.name = name if name is not None else f"enc{kbps:g}-{mode}"

    def encode(self, wav24: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Codes (1, n_q, frames) and the scale of a (1, 1, T) waveform at 24 kHz."""
        previous = self.model.bandwidth
        self.model.set_target_bandwidth(self.bitrate_kbps)
        try:
            ((codes, scale),) = self.model.encode(wav24)
        finally:
            self.model.bandwidth = previous
        return codes, scale

    def process_full(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> Processed:
        """Degrade, encode, damage the stream, conceal, decode, back to 16 kHz."""
        x = condition.degrade_input(wav16k, rng_seed, pool)
        n = len(x)
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            wav = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
            wav24 = taf.resample(wav, SAMPLE_RATE, CODEC_RATE)[None, None]
            codes, scale = self.encode(wav24)
            n_frames = codes.shape[-1]
            damaged, packet_mask = damage_stream(
                codes[0].cpu().numpy(),
                condition,
                rng_seed,
                self.model.bits_per_codebook,
                n,
            )
            emb = self.model.quantizer.decode(
                torch.from_numpy(damaged).to(device)[:, None]
            )
            emb = conceal(emb, lost_frames(packet_mask, n_frames), self.mode)
            out = self.decoder(emb)
            if scale is not None:
                out = out * scale.view(-1, 1, 1)
            back = taf.resample(out[0, :, : wav24.shape[-1]], CODEC_RATE, SAMPLE_RATE)
        wav16 = fit_length(back[0].cpu().numpy(), n)
        return Processed(
            wav16, self.bitrate_kbps, len(packet_mask), int(packet_mask.sum())
        )

    def process(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        return self.process_full(wav16k, condition, rng_seed, pool).wav


class InputOnly:
    """No codec: the input after the condition's degradation, for the reference rows."""

    name = "input"
    bitrate_kbps = None

    def process_full(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> Processed:
        return Processed(condition.degrade_input(wav16k, rng_seed, pool), None, 0, 0)

    def process(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        return self.process_full(wav16k, condition, rng_seed, pool).wav


class OpusUnavailable(RuntimeError):
    """The opuslib package or libopus cannot be loaded."""


def load_opuslib() -> Any:
    """Import opuslib when it is needed: it raises a bare Exception without libopus."""
    try:
        return importlib.import_module("opuslib")
    except Exception as error:
        raise OpusUnavailable(f"opuslib cannot be loaded: {error}") from error


def decode_or_conceal(
    decoder: Any, data: bytes, error_type: type[Exception]
) -> np.ndarray:
    """One 40 ms packet of int16 samples; an empty or refused packet is concealed."""
    try:
        raw = decoder.decode(data, PACKET_SAMPLES_16K)
    except error_type:
        raw = decoder.decode(b"", PACKET_SAMPLES_16K)
    return fit_length(np.frombuffer(raw, dtype=np.int16), PACKET_SAMPLES_16K)


def libopus_switch(lib: Any, encoder: Any, name: str) -> int:
    """An on/off control of the encoder; opuslib 3.0.1 has no dtx property."""
    if hasattr(encoder, name):
        return getattr(encoder, name)
    getter = getattr(lib.api.ctl, f"get_{name}")
    return lib.api.encoder.encoder_ctl(encoder.encoder_state, getter)


class OpusCodec:
    """libopus at a constant bitrate with 40 ms packets and its own concealment."""

    def __init__(self, bitrate_bps: int, lib: Any = None) -> None:
        self.lib = lib if lib is not None else load_opuslib()
        self.bitrate_bps = bitrate_bps
        self.bitrate_kbps = bitrate_bps / 1000
        self.name = f"opus{bitrate_bps // 1000}"

    def new_encoder(self) -> Any:
        """A mono 16 kHz VOIP encoder at a constant bitrate, with FEC and DTX off."""
        encoder = self.lib.Encoder(SAMPLE_RATE, 1, self.lib.APPLICATION_VOIP)
        encoder.bitrate = self.bitrate_bps
        encoder.vbr = 0
        encoder.complexity = OPUS_COMPLEXITY
        # opuslib 3.0.1 cannot write these two switches (its setters drop the value
        # or call the getter), so they are read back: libopus starts with both off
        for name in ("inband_fec", "dtx"):
            if libopus_switch(self.lib, encoder, name) != 0:
                raise RuntimeError(f"the libopus encoder starts with {name} on")
        return encoder

    def settings(self) -> dict[str, int]:
        """The encoder settings read back from libopus, for the result files."""
        encoder = self.new_encoder()
        return {
            "bitrate_bps": encoder.bitrate,
            "vbr": encoder.vbr,
            "complexity": encoder.complexity,
            "inband_fec": encoder.inband_fec,
            "lookahead": encoder.lookahead,
            "frame_samples": PACKET_SAMPLES_16K,
        }

    def details(self) -> dict[str, Any]:
        """What else the encoder reports: the DTX switch and the libopus version."""
        try:
            version = self.lib.api.info.get_version_string().decode()
        except Exception:
            version = "unknown"
        encoder = self.new_encoder()
        return {"dtx": libopus_switch(self.lib, encoder, "dtx"), "libopus": version}

    def process_full(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> Processed:
        """Degrade, encode in 640-sample packets, damage them, decode, align."""
        x = condition.degrade_input(wav16k, rng_seed, pool)
        n = len(x)
        encoder = self.new_encoder()
        decoder = self.lib.Decoder(SAMPLE_RATE, 1)
        lookahead = encoder.lookahead
        total = n_packets(n + lookahead)
        pcm = np.zeros(total * PACKET_SAMPLES_16K, dtype=np.int16)
        pcm[:n] = np.clip(
            np.round(np.asarray(x, dtype=np.float64) * 32768), -32768, 32767
        )
        sent = [
            encoder.encode(
                pcm[i : i + PACKET_SAMPLES_16K].tobytes(), PACKET_SAMPLES_16K
            )
            for i in range(0, len(pcm), PACKET_SAMPLES_16K)
        ]
        lost = condition.loss_mask(total, rng_seed)
        received = condition.flip_packets(sent, rng_seed)
        decoded = [
            decode_or_conceal(decoder, b"" if lost[k] else packet, self.lib.OpusError)
            for k, packet in enumerate(received)
        ]
        wav = (
            np.concatenate(decoded)[lookahead : lookahead + n].astype(np.float32)
            / 32768
        )
        kbps = 8 * sum(len(p) for p in sent) / (total * PACKET_SECONDS) / 1000
        return Processed(fit_length(wav, n), kbps, total, int(lost.sum()))

    def process(
        self,
        wav16k: np.ndarray,
        condition: Condition,
        rng_seed: int,
        pool: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        return self.process_full(wav16k, condition, rng_seed, pool).wav


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """SHA-256 over the sorted names, dtypes, shapes and raw values of the tensors."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def settle_weight_norm(model: EncodecModel) -> EncodecModel:
    """One forward pass without a graph, so that the model can be deep-copied."""
    device = next(model.parameters()).device
    # a fresh weight-norm weight keeps a graph, which deepcopy refuses
    with torch.no_grad():
        model.decode(model.encode(torch.zeros(1, 1, CODEC_RATE // 10, device=device)))
    return model


def load_encodec(device: str = "cpu") -> EncodecModel:
    """The pretrained 24 kHz EnCodec from the library's own download, in eval mode."""
    return settle_weight_norm(EncodecModel.encodec_model_24khz().to(device).eval())


def choose_device(name: str = "auto") -> str:
    """cuda when asked for or when available under auto, else cpu."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def get_encodec(weights: str = "pretrained", device: str = "cpu") -> EncodecModel:
    """The pretrained model, or the random-weight model of the tests."""
    if weights == "pretrained":
        return load_encodec(device)
    if weights == "random":
        return random_encodec(0).to(device)
    raise ValueError(f"unknown weights {weights!r}, use one of {WEIGHT_SOURCES}")


def he_initialise(model: EncodecModel) -> None:
    """He-normal weights for every convolution, zero for every bias."""
    for module in model.modules():
        if isinstance(module, nn.Conv1d | nn.ConvTranspose1d) and hasattr(
            module, "weight_v"
        ):
            fan_in = module.in_channels * module.kernel_size[0]
            if isinstance(module, nn.ConvTranspose1d):
                fan_in //= module.stride[0]
            nn.init.normal_(module.weight_v, 0.0, math.sqrt(2.0 / fan_in))
            module.weight_g.data.copy_(
                module.weight_v.data.norm(dim=(1, 2), keepdim=True)
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if name.startswith("bias"):
                    nn.init.zeros_(param)


def fill_codebooks(model: EncodecModel, probe: torch.Tensor) -> None:
    """Fill each codebook with frame embeddings of the probe, residual by residual."""
    with torch.no_grad():
        residual = model.encoder(probe)[0].T
        for layer in model.quantizer.vq.layers:
            book = layer._codebook
            rows = torch.randint(0, residual.shape[0], (book.codebook_size,))
            noise = torch.randn(book.codebook_size, residual.shape[1])
            entries = residual[rows] + 0.1 * residual.std() * noise
            book.embed.copy_(entries)
            book.embed_avg.copy_(entries)
            book.cluster_size.fill_(1.0)
            book.inited.fill_(1.0)
            residual = residual - book.embed[book.encode(residual)]


def match_output_level(model: EncodecModel, probe: torch.Tensor) -> None:
    """Scale the last decoder convolution so the 6 kbps output has the probe's RMS."""
    last = [m for m in model.decoder.modules() if isinstance(m, nn.Conv1d)][-1]
    with torch.no_grad():
        codes = model.quantizer.encode(model.encoder(probe), model.frame_rate, 6.0)
        out = model.decoder(model.quantizer.decode(codes))
        last.weight_g.mul_(probe.pow(2).mean().sqrt() / out.pow(2).mean().sqrt())


def random_encodec(seed: int = 0, normalize: bool = False) -> EncodecModel:
    """24 kHz EnCodec with the pretrained architecture and random weights, for tests."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EncodecModel._get_model(
            [1.5, 3.0, 6.0, 12.0, 24.0],
            CODEC_RATE,
            1,
            True,
            "weight_norm",
            normalize,
            None,
            "random",
        )
        he_initialise(model)
        model.eval()
        rng = np.random.default_rng(seed)
        probe = np.concatenate(
            [voice_like(2 * CODEC_RATE, rng, CODEC_RATE) for _ in range(4)]
        )
        probe = torch.from_numpy(probe)[None, None]
        if normalize:
            probe = probe / probe.pow(2).mean().sqrt()
        fill_codebooks(model, probe)
        match_output_level(model, probe)
    return model
