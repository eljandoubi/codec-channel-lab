"""Fine-tune the EnCodec decoder on damaged streams, encoder and codebooks frozen."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from encodec import EncodecModel

from codec_channel.channel import stable_seed
from codec_channel.codecs import conceal, damage_stream, lost_frames
from codec_channel.conditions import Condition


@dataclass(frozen=True)
class Component:
    """One part of the training mixture: a condition kind and its parameter ranges."""

    kind: str
    weight: float
    ranges: dict[str, tuple[float, float, str]]


COMPONENTS = (
    Component("clean", 0.20, {}),
    Component("iid_loss", 0.25, {"p": (0.05, 0.40, "uniform")}),
    Component(
        "burst_loss",
        0.25,
        {"mean_loss": (0.05, 0.35, "uniform"), "mean_burst": (2.0, 6.0, "uniform")},
    ),
    Component("bit_errors", 0.20, {"ber": (1e-3, 3e-2, "log")}),
    Component(
        "loss_ber", 0.10, {"p": (0.05, 0.30, "uniform"), "ber": (1e-3, 1e-2, "log")}
    ),
)
CLEAN = Condition("clean", "clean")


def mixture_spec() -> list[dict[str, Any]]:
    """The mixture as plain data, for the result file."""
    return [
        {
            "kind": c.kind,
            "weight": c.weight,
            "ranges": {k: list(v) for k, v in c.ranges.items()},
        }
        for c in COMPONENTS
    ]


def draw_condition(rng: np.random.Generator) -> Condition:
    """One training condition: a kind by weight, then each parameter from its range."""
    weights = [c.weight for c in COMPONENTS]
    component = COMPONENTS[rng.choice(len(COMPONENTS), p=weights)]
    params = {}
    for name, (low, high, scale) in component.ranges.items():
        if scale == "log":
            params[name] = float(10 ** rng.uniform(math.log10(low), math.log10(high)))
        else:
            params[name] = float(rng.uniform(low, high))
    label = ",".join(f"{k}={v:.4g}" for k, v in params.items())
    return Condition(f"{component.kind}({label})", component.kind, params)


def training_damage(
    damage: str, seed: int, step: int, batch_size: int
) -> tuple[list[Condition], list[int]]:
    """The condition and the damage seed of every sample of one training step."""
    if damage not in ("mixture", "none"):
        raise ValueError(f"damage is mixture or none, not {damage!r}")
    conditions, seeds = [], []
    for i in range(batch_size):
        rng = np.random.default_rng(stable_seed("mixture", seed, step, i))
        conditions.append(draw_condition(rng) if damage == "mixture" else CLEAN)
        seeds.append(stable_seed("train", seed, step, i))
    return conditions, seeds


def damaged_embeddings(
    model: EncodecModel,
    codes: torch.Tensor,
    conditions: Sequence[Condition],
    seeds: Sequence[int],
    n_samples: int,
) -> torch.Tensor:
    """Embeddings (B, D, F) of codes (B, n_q, F) after each sample's own damage."""
    n_frames = codes.shape[-1]
    arrays = codes.cpu().numpy()
    damaged, lost = [], []
    for array, condition, seed in zip(arrays, conditions, seeds, strict=True):
        tokens, packet_mask = damage_stream(
            array, condition, seed, model.bits_per_codebook, n_samples
        )
        damaged.append(tokens)
        lost.append(lost_frames(packet_mask, n_frames))
    stacked = torch.from_numpy(np.stack(damaged)).to(codes.device)
    emb = model.quantizer.decode(stacked.transpose(0, 1))
    return torch.cat([conceal(emb[i : i + 1], lost[i], "ft") for i in range(len(lost))])


def learning_rate(
    step: int, base: float, warmup: int, total: int, final_fraction: float
) -> float:
    """Linear warm-up to base, then cosine decay to final_fraction of base."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (final_fraction + (1.0 - final_fraction) * cosine)
