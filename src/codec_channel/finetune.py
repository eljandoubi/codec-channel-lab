"""Fine-tune the EnCodec decoder on damaged streams, encoder and codebooks frozen."""

import argparse
import copy
import hashlib
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio.functional as taf
from encodec import EncodecModel

from codec_channel.channel import stable_seed
from codec_channel.codecs import (
    CODEC_RATE,
    SAMPLE_RATE,
    WEIGHT_SOURCES,
    EncodecCodec,
    choose_device,
    conceal,
    damage_stream,
    get_encodec,
    lost_frames,
    state_dict_sha256,
)
from codec_channel.conditions import Condition
from codec_channel.data import (
    CropSampler,
    Utterance,
    ids_sha256,
    load_crops,
    load_manifest,
)
from codec_channel.losses import FFT_SIZES, LOSS_WEIGHTS, loss_parts, total_loss
from codec_channel.records import diff_settings, read_json, run_record, write_json

TRAIN_SUBSET = "train-clean-100"
VALID_SUBSET = "dev-clean"
PARITY_TOLERANCE = 1e-6
DESIGN = (
    "A fine-tune and its control share the crops, batch order, number of steps, "
    "learning-rate schedule, loss and seed; only the damage applied to the "
    "tokens differs."
)


def say(message: str) -> None:
    print(message, flush=True)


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


@dataclass(frozen=True)
class Settings:
    """Everything that decides the result of a run; checkpoints store it."""

    name: str
    n_q: int
    damage: str = "mixture"
    seed: int = 0
    steps: int = 4000
    batch_size: int = 16
    crop_seconds: float = 1.0
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup: int = 200
    final_lr_fraction: float = 0.1
    clip: float = 1.0
    val_every: int = 500
    val_crops: int = 64
    ckpt_every: int = 500
    weights: str = "pretrained"


def batch_parts(
    codec: EncodecCodec,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    wav16: np.ndarray,
    conditions: Sequence[Condition],
    seeds: Sequence[int],
    amp: bool,
) -> dict[str, torch.Tensor]:
    """Loss terms of the student against the teacher on a batch of 16 kHz crops."""
    model = codec.model
    device = next(model.parameters()).device
    wav24 = taf.resample(torch.from_numpy(wav16).to(device), SAMPLE_RATE, CODEC_RATE)
    with torch.no_grad():
        codes, _ = codec.encode(wav24[:, None])
        target = teacher(model.quantizer.decode(codes.transpose(0, 1)))
        emb = damaged_embeddings(model, codes, conditions, seeds, wav16.shape[-1])
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        out = student(emb)
    return loss_parts(out.float(), target)


def check_parity(
    codec: EncodecCodec,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    wav16: np.ndarray,
) -> float:
    """Loss of the untrained student on clean streams in fp32; it must be about zero."""
    clean = [CLEAN] * len(wav16)
    with torch.no_grad():
        parts = batch_parts(
            codec, teacher, student, wav16, clean, [0] * len(clean), False
        )
    loss = total_loss(parts).item()
    if not loss < PARITY_TOLERANCE:
        raise RuntimeError(
            f"parity check failed: on undamaged tokens the student differs from "
            f"the teacher (loss {loss:.3g}, limit {PARITY_TOLERANCE:g})"
        )
    return loss


def validate(
    codec: EncodecCodec,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    wavs: np.ndarray,
    conditions: Sequence[Condition],
    seeds: Sequence[int],
    batch_size: int,
) -> float:
    """Mean loss over the fixed validation crops, with their fixed damage, in fp32."""
    student.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(wavs), batch_size):
            part = slice(i, i + batch_size)
            parts = batch_parts(
                codec,
                teacher,
                student,
                wavs[part],
                conditions[part],
                seeds[part],
                False,
            )
            total += total_loss(parts).item() * len(wavs[part])
    student.train()
    mean = total / len(wavs)
    if not math.isfinite(mean):
        raise FloatingPointError(f"the validation loss is {mean}")
    return mean


def save_atomic(path: Path, payload: dict[str, Any]) -> None:
    """torch.save to a temporary name, then rename, so a crash keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def frozen_sha256(model: EncodecModel) -> str:
    """Digest of the encoder and quantizer tensors, which training must not change."""
    names = ("encoder.", "quantizer.")
    state = {k: v for k, v in model.state_dict().items() if k.startswith(names)}
    return state_dict_sha256(state)


def chain_digest(previous: str, step: int, crops: Sequence[Any]) -> str:
    """SHA-256 chain over the crops of every step: same crops give the same digest."""
    text = ";".join(f"{c.utterance.id}:{c.start}" for c in crops)
    return hashlib.sha256(f"{previous}|{step}|{text}".encode()).hexdigest()


def settings_record(
    settings: Settings,
    weights_sha256: str,
    kbps: float,
    amp: bool,
    train_manifest: Sequence[Utterance],
    valid_manifest: Sequence[Utterance],
) -> dict[str, Any]:
    """Settings plus what they depend on: weights, data lists, loss and mixture."""
    return {
        **asdict(settings),
        "kbps": kbps,
        "amp": amp,
        "weights_sha256": weights_sha256,
        "train_ids_sha256": ids_sha256(u.id for u in train_manifest),
        "valid_ids_sha256": ids_sha256(u.id for u in valid_manifest),
        "loss_weights": dict(LOSS_WEIGHTS),
        "fft_sizes": list(FFT_SIZES),
        "mixture": mixture_spec() if settings.damage == "mixture" else None,
    }


def finetune(
    settings: Settings,
    model: EncodecModel,
    root: Path,
    models_dir: Path,
    results_dir: Path,
    device: str = "cpu",
    stop_at: int | None = None,
    restart: bool = False,
    log: Callable[[str], None] = say,
    train_manifest: Sequence[Utterance] | None = None,
    valid_manifest: Sequence[Utterance] | None = None,
) -> dict[str, Any] | None:
    """Train the decoder of a copy of model; the result dict, or None if stopped."""
    if model.normalize:
        raise ValueError("fine-tuning needs a model without scale side information")
    if train_manifest is None:
        train_manifest = load_manifest(root, TRAIN_SUBSET)
    if valid_manifest is None:
        valid_manifest = load_manifest(root, VALID_SUBSET)
    sampler = CropSampler(train_manifest, "train", settings.crop_seconds)
    valid_sampler = CropSampler(valid_manifest, "valid", settings.crop_seconds)
    amp = device.startswith("cuda")
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    codec = EncodecCodec(frozen, settings.n_q)
    teacher = frozen.decoder
    student = copy.deepcopy(model.decoder).requires_grad_(True).train()
    frozen_before = frozen_sha256(frozen)
    config = settings_record(
        settings,
        state_dict_sha256(model.state_dict()),
        codec.bitrate_kbps,
        amp,
        train_manifest,
        valid_manifest,
    )
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step_path = models_dir / settings.name / "step.pt"
    best_path = models_dir / settings.name / "best.pt"
    result_path = results_dir / f"finetune_{settings.name}.json"
    if restart:
        for path in (step_path, best_path, result_path):
            path.unlink(missing_ok=True)
    valid_wavs = load_crops(
        root, valid_sampler.fixed(settings.val_crops, settings.seed), "valid"
    )
    valid_conditions = [
        draw_condition(
            np.random.default_rng(stable_seed("valid-mixture", settings.seed, i))
        )
        for i in range(len(valid_wavs))
    ]
    valid_seeds = [
        stable_seed("valid", settings.seed, i) for i in range(len(valid_wavs))
    ]

    def validation_loss() -> float:
        return validate(
            codec,
            teacher,
            student,
            valid_wavs,
            valid_conditions,
            valid_seeds,
            settings.batch_size,
        )

    def save_best(step: int, loss: float) -> None:
        state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        save_atomic(
            best_path,
            {
                "decoder": state,
                "step": step,
                "val_loss": loss,
                "weights_sha256": config["weights_sha256"],
                "decoder_sha256": state_dict_sha256(state),
                "name": settings.name,
                "n_q": settings.n_q,
                "damage": settings.damage,
            },
        )

    if step_path.exists():
        checkpoint = torch.load(step_path, map_location=device, weights_only=True)
        changes = diff_settings(checkpoint["settings"], config)
        if changes:
            raise ValueError(
                "the checkpoint was made with other settings (rerun with --restart "
                "to discard it):\n  " + "\n  ".join(changes)
            )
        student.load_state_dict(checkpoint["decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["state"]
        log(f"{settings.name}: resuming from step {state['step']}")
        if state["step"] >= settings.steps and result_path.exists():
            log(f"{settings.name}: already complete, see {result_path}")
            return read_json(result_path)
    else:
        first = load_crops(
            root, sampler.batch(settings.seed, 0, settings.batch_size), "train"
        )
        parity = check_parity(codec, teacher, student, first)
        loss = validation_loss()
        state = {
            "step": 0,
            "curve": [{"step": 0, "loss": loss}],
            "best_step": None,
            "best_loss": math.inf,
            "train_loss": [],
            "crops_chain": "",
            "parity_loss": parity,
            "seconds": 0.0,
            "sessions": [],
        }
        log(
            f"{settings.name}: parity loss {parity:.2g}, "
            f"validation at step 0: {loss:.4f}"
        )
    if stop_at is not None and stop_at <= state["step"]:
        raise ValueError(f"the run is already at step {state['step']}, past {stop_at}")
    state["sessions"].append({"start_step": state["step"], "run": run_record(device)})
    started = time.perf_counter()

    def save_checkpoint() -> None:
        nonlocal started
        now = time.perf_counter()
        state["seconds"] += now - started
        started = now
        save_atomic(
            step_path,
            {
                "decoder": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
                "settings": config,
            },
        )

    for step in range(state["step"], settings.steps):
        lr = learning_rate(
            step,
            settings.lr,
            settings.warmup,
            settings.steps,
            settings.final_lr_fraction,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        crops = sampler.batch(settings.seed, step, settings.batch_size)
        state["crops_chain"] = chain_digest(state["crops_chain"], step, crops)
        conditions, seeds = training_damage(
            settings.damage, settings.seed, step, settings.batch_size
        )
        optimizer.zero_grad(set_to_none=True)
        parts = batch_parts(
            codec,
            teacher,
            student,
            load_crops(root, crops, "train"),
            conditions,
            seeds,
            amp,
        )
        loss = total_loss(parts)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"the loss is {loss.item()} at step {step}; "
                f"the last checkpoint is unchanged"
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            student.parameters(), settings.clip, error_if_nonfinite=not amp
        )
        scaler.step(optimizer)
        scaler.update()
        state["train_loss"].append(round(loss.item(), 6))
        done = state["step"] = step + 1
        if done % 50 == 0:
            recent = state["train_loss"][-50:]
            log(
                f"{settings.name}: step {done}/{settings.steps} "
                f"loss {sum(recent) / len(recent):.4f} lr {lr:.2e}"
            )
        if done % settings.val_every == 0 or done == settings.steps:
            loss_now = validation_loss()
            state["curve"].append({"step": done, "loss": loss_now})
            improved = loss_now < state["best_loss"]
            if improved:
                state["best_step"], state["best_loss"] = done, loss_now
                save_best(done, loss_now)
            log(
                f"{settings.name}: validation at step {done}: {loss_now:.4f}"
                + (" (best)" if improved else "")
            )
        stopping = stop_at is not None and done == stop_at and done < settings.steps
        if done % settings.ckpt_every == 0 or done == settings.steps or stopping:
            save_checkpoint()
        if stopping:
            log(f"{settings.name}: stopped at step {done}; run it again to continue")
            return None
    if frozen_sha256(frozen) != frozen_before:
        raise RuntimeError("the frozen encoder or quantizer changed during training")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    result = {
        "name": settings.name,
        "design": DESIGN,
        "settings": config,
        "n_q": settings.n_q,
        "kbps": codec.bitrate_kbps,
        "damage": settings.damage,
        "steps_done": state["step"],
        "validation": {
            "every": settings.val_every,
            "crops": settings.val_crops,
            "curve": state["curve"],
            "best_step": state["best_step"],
            "best_loss": state["best_loss"],
        },
        "train_loss": state["train_loss"],
        "crops_sha256": state["crops_chain"],
        "parity_loss": state["parity_loss"],
        "decoder_parameters": sum(p.numel() for p in student.parameters()),
        "seconds": state["seconds"],
        "weights_sha256": config["weights_sha256"],
        "frozen_sha256": frozen_before,
        "decoder_sha256": best["decoder_sha256"],
        "sessions": state["sessions"],
    }
    write_json(result_path, result)
    log(f"{settings.name}: wrote {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    defaults = Settings(name="", n_q=0)
    parser = argparse.ArgumentParser(
        prog="chan-finetune",
        description="Fine-tune the EnCodec decoder on damaged token streams.",
    )
    parser.add_argument("--name", required=True, help="run name, e.g. ft_nq4")
    parser.add_argument("--n-q", type=int, required=True, help="codebooks: 2, 4 or 8")
    parser.add_argument(
        "--damage",
        choices=("mixture", "none"),
        default=defaults.damage,
        help="none trains on clean tokens only, the control run",
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="LibriSpeech root"
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--crop-seconds", type=float, default=defaults.crop_seconds)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup", type=int, default=defaults.warmup)
    parser.add_argument("--val-every", type=int, default=defaults.val_every)
    parser.add_argument("--val-crops", type=int, default=defaults.val_crops)
    parser.add_argument("--ckpt-every", type=int, default=defaults.ckpt_every)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument(
        "--weights",
        choices=WEIGHT_SOURCES,
        default=defaults.weights,
        help="random is for tests and the quick run, never for results",
    )
    parser.add_argument(
        "--stop-at",
        type=int,
        help="stop after this step and keep a checkpoint; run again to continue",
    )
    parser.add_argument(
        "--restart", action="store_true", help="discard the checkpoint of this name"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings(
        name=args.name,
        n_q=args.n_q,
        damage=args.damage,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        crop_seconds=args.crop_seconds,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        val_every=args.val_every,
        val_crops=args.val_crops,
        ckpt_every=args.ckpt_every,
        weights=args.weights,
    )
    device = choose_device(args.device)
    model = get_encodec(args.weights, device)
    finetune(
        settings,
        model,
        args.data,
        args.models,
        args.results,
        device,
        args.stop_at,
        args.restart,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
