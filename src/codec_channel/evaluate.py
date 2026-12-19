"""Evaluate each system on its planned conditions, one result file per system."""

import argparse
import copy
import multiprocessing
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from encodec import EncodecModel

from codec_channel.codecs import (
    WEIGHT_SOURCES,
    Codec,
    EncodecCodec,
    InputOnly,
    OpusCodec,
    choose_device,
    get_encodec,
    state_dict_sha256,
)
from codec_channel.conditions import CONDITIONS, PLAN, Condition, pair_seed
from codec_channel.data import (
    EVAL_SUBSET,
    Utterance,
    ids_sha256,
    load_manifest,
    read_audio,
    select_eval_set,
)
from codec_channel.metrics import (
    UndefinedMetricWarning,
    load_utmos,
    pesq_wb,
    si_sdr,
    stoi_score,
    utmos,
)
from codec_channel.records import diff_settings, read_json, run_record, write_json

BASE_SEED = 0
PACKET_MS = 40
EVAL_UTTERANCES = 80
FT_RUNS = {
    "enc1.5-ft": "ft_nq2",
    "enc3-ft": "ft_nq4",
    "enc1.5-ftclean": "ftclean_nq2",
    "enc3-ftclean": "ftclean_nq4",
}
UTMOS_CHOICES = ("clean", "all", "none")
FROZEN_MODES = ("zero", "repeat", "interp")
ENCODEC_MODES = (*FROZEN_MODES, "ft", "ftclean")


def say(message: str) -> None:
    print(message, flush=True)


def parse_system(system: str) -> tuple[str, float | None, str | None]:
    """Family, kbps and receiver mode of a system id such as enc3-ft or opus6."""
    if system == "input":
        return "input", None, None
    if system.startswith("opus") and system[4:].isdigit():
        return "opus", float(system[4:]), None
    if system.startswith("enc") and "-" in system:
        rate, _, mode = system[3:].partition("-")
        if mode in ENCODEC_MODES:
            return "enc", float(rate), mode
    raise ValueError(f"{system!r} is not a system id, use one of {list(PLAN)}")


def load_decoder(
    model: EncodecModel, path: Path, weights_sha256: str
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """The fine-tuned decoder of a checkpoint, checked against weights and digest."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run chan-finetune first")
    device = next(model.parameters()).device
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["weights_sha256"] != weights_sha256:
        raise ValueError(f"{path} was fine-tuned from other weights than these")
    decoder = copy.deepcopy(model.decoder).requires_grad_(False)
    decoder.load_state_dict(checkpoint["decoder"])
    digest = state_dict_sha256(decoder.state_dict())
    if digest != checkpoint["decoder_sha256"]:
        raise ValueError(f"{path} does not match its own digest")
    info = {
        "decoder_run": path.parent.name,
        "decoder_sha256": digest,
        "decoder_step": checkpoint["step"],
        "decoder_damage": checkpoint["damage"],
    }
    return decoder.eval(), info


def build_system(
    system: str, model: EncodecModel, models_dir: Path, weights_sha256: str
) -> tuple[Codec, dict[str, Any]]:
    """The codec of a system id and what to record about its weights."""
    family, kbps, mode = parse_system(system)
    if family == "input":
        return InputOnly(), {}
    if family == "opus":
        codec = OpusCodec(round(kbps * 1000))
        return codec, {"opus": codec.settings()}
    n_q = round(kbps * 1000 / (model.bits_per_codebook * model.frame_rate))
    if mode in FROZEN_MODES:
        return EncodecCodec(model, n_q, mode, name=system), {}
    run = FT_RUNS[system]
    decoder, info = load_decoder(model, models_dir / run / "best.pt", weights_sha256)
    return EncodecCodec(model, n_q, "ft", decoder, name=system), info


def score_pair(pair: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """PESQ, STOI and SI-SDR of one decoded signal against its clean reference."""
    ref, deg = pair
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        return {
            "pesq": pesq_wb(ref, deg),
            "stoi": stoi_score(ref, deg),
            "si_sdr": si_sdr(ref, deg),
        }


class Scorer:
    """Scores pairs in a spawn pool of workers, or in this process with none."""

    def __init__(self, workers: int = 2) -> None:
        context = multiprocessing.get_context("spawn")
        self.pool = context.Pool(workers) if workers > 0 else None

    def submit(
        self, ref: np.ndarray, deg: np.ndarray
    ) -> Callable[[], dict[str, float]]:
        """Start scoring a pair and return a function that waits for the scores."""
        if self.pool is None:
            scores = score_pair((ref, deg))
            return lambda: scores
        return self.pool.apply_async(score_pair, ((ref, deg),)).get

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def __enter__(self) -> "Scorer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_eval_set(root: Path, n: int) -> tuple[list[Utterance], list[np.ndarray]]:
    """The n utterances of the evaluation set and their 16 kHz waveforms."""
    manifest = load_manifest(root, EVAL_SUBSET)
    utterances = select_eval_set(manifest, n=n)
    return utterances, [read_audio(root, u, "eval") for u in utterances]


def describe(condition: Condition) -> dict[str, Any]:
    return {
        "id": condition.id,
        "kind": condition.kind,
        "params": dict(condition.params),
    }


class Evaluation:
    """The evaluation set, the scorer and the options shared by every system."""

    def __init__(
        self,
        utterances: Sequence[Utterance],
        wavs: Sequence[np.ndarray],
        scorer: Scorer,
        results_dir: Path,
        device: str = "cpu",
        weights: str = "pretrained",
        weights_sha256: str = "",
        utmos_on: Sequence[str] = (),
        predictor: Callable | None = None,
        overwrite: bool = False,
        log: Callable[[str], None] = say,
    ) -> None:
        self.utterances, self.wavs, self.scorer = utterances, wavs, scorer
        self.results_dir, self.device = results_dir, device
        self.weights, self.weights_sha256 = weights, weights_sha256
        self.utmos_on, self.predictor = set(utmos_on), predictor
        self.overwrite, self.log = overwrite, log

    def settings(
        self, system: str, codec: Codec, extra: dict[str, Any]
    ) -> dict[str, Any]:
        """What must be equal for a result file to be extended by a new run."""
        return {
            "system": system,
            "kbps_nominal": codec.bitrate_kbps,
            "n_utterances": len(self.utterances),
            "n_speakers": len({u.speaker for u in self.utterances}),
            "eval_ids_sha256": ids_sha256(u.id for u in self.utterances),
            "base_seed": BASE_SEED,
            "packet_ms": PACKET_MS,
            "weights": self.weights,
            "weights_sha256": self.weights_sha256,
            **extra,
        }

    def wants_utmos(self, condition: Condition) -> bool:
        return self.predictor is not None and condition.id in self.utmos_on

    def run_condition(self, codec: Codec, condition: Condition) -> dict[str, Any]:
        """Process every utterance, score it, and return the per-utterance arrays."""
        started = time.perf_counter()
        decoded, waits, packets = [], [], []
        for utt, wav in zip(self.utterances, self.wavs, strict=True):
            others = [
                w
                for u, w in zip(self.utterances, self.wavs, strict=True)
                if u.speaker != utt.speaker
            ]
            done = codec.process_full(
                wav, condition, pair_seed(BASE_SEED, utt.id, condition), others
            )
            waits.append(self.scorer.submit(wav, done.wav))
            decoded.append(done.wav)
            packets.append(done)
        codec_seconds = time.perf_counter() - started
        scores = [wait() for wait in waits]
        mos = utmos(decoded, self.predictor) if self.wants_utmos(condition) else None
        return {
            "condition": describe(condition),
            "seconds": time.perf_counter() - started,
            "codec_seconds": codec_seconds,
            "utterances": [u.id for u in self.utterances],
            "speakers": [u.speaker for u in self.utterances],
            "pesq": [s["pesq"] for s in scores],
            "stoi": [s["stoi"] for s in scores],
            "si_sdr": [s["si_sdr"] for s in scores],
            "utmos": mos,
            "kbps": [p.kbps for p in packets],
            "n_packets": [p.n_packets for p in packets],
            "n_lost": [p.n_lost for p in packets],
        }

    def run_system(
        self,
        system: str,
        codec: Codec,
        extra: dict[str, Any],
        conditions: Sequence[Condition],
    ) -> Path:
        """Run the missing conditions of one system and write eval_<system>.json."""
        path = self.results_dir / f"eval_{system}.json"
        settings = self.settings(system, codec, extra)
        payload = None
        if path.exists():
            old = read_json(path)
            changes = diff_settings(old["settings"], settings)
            if changes and not self.overwrite:
                raise ValueError(
                    f"{path} was made with other settings (use --overwrite to "
                    "replace it):\n  " + "\n  ".join(changes)
                )
            payload = None if changes else old
        if payload is None:
            payload = {
                "system": system,
                "settings": settings,
                "sessions": [],
                "conditions": {},
            }
        started_session = False
        for i, condition in enumerate(conditions, 1):
            label = f"{system} {condition.id} ({i}/{len(conditions)})"
            entry = payload["conditions"].get(condition.id)
            current = isinstance(entry, dict) and entry["condition"] == describe(
                condition
            )
            if current and (
                not self.wants_utmos(condition) or entry["utmos"] is not None
            ):
                self.log(f"{label}: done earlier, skipped")
                continue
            if not started_session:
                payload["sessions"].append({"run": run_record(self.device)})
                started_session = True
            entry = self.run_condition(codec, condition)
            entry["session"] = len(payload["sessions"]) - 1
            payload["conditions"][condition.id] = entry
            write_json(path, payload)
            self.log(
                f"{label}: {len(entry['pesq'])} utterances in "
                f"{entry['seconds']:.1f} s, {summary(entry)}"
            )
        if not path.exists():
            write_json(path, payload)
        return path


def summary(entry: dict[str, Any]) -> str:
    """Mean PESQ and STOI of an entry, and how many scores were undefined."""
    pesq_scores = np.array(
        [np.nan if v is None else v for v in entry["pesq"]], dtype=float
    )
    stoi_scores = np.array(
        [np.nan if v is None else v for v in entry["stoi"]], dtype=float
    )
    undefined = int(np.isnan(pesq_scores).sum() + np.isnan(stoi_scores).sum())
    if undefined == pesq_scores.size * 2:
        return "no score defined"
    text = f"PESQ {np.nanmean(pesq_scores):.2f}, STOI {np.nanmean(stoi_scores):.3f}"
    return text + (f", {undefined} undefined" if undefined else "")


def check_ids(
    values: Sequence[str] | None, valid: Sequence[str], what: str
) -> list[str]:
    """The ids as a list, or all valid ids when none are given; unknown ids fail."""
    if values is None:
        return list(valid)
    unknown = [v for v in values if v not in valid]
    if unknown:
        raise ValueError(f"unknown {what} {unknown}, use some of {list(valid)}")
    return list(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chan-eval",
        description="Score each system on its planned conditions.",
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="LibriSpeech root"
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--systems", nargs="+", help="system ids, default all")
    parser.add_argument(
        "--conditions", nargs="+", help="condition ids, default the plan"
    )
    parser.add_argument(
        "--limit-utts", type=int, default=EVAL_UTTERANCES, help="evaluation set size"
    )
    parser.add_argument(
        "--utmos",
        choices=UTMOS_CHOICES,
        default="clean",
        help="conditions scored with UTMOS",
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="metric processes, 0 for none"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument(
        "--weights",
        choices=WEIGHT_SOURCES,
        default="pretrained",
        help="random is for tests and the quick run, never for results",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace files made with other settings",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    systems = check_ids(args.systems, list(PLAN), "system")
    wanted = check_ids(args.conditions, list(CONDITIONS), "condition")
    device = choose_device(args.device)
    model = get_encodec(args.weights, device)
    weights_sha256 = state_dict_sha256(model.state_dict())
    utterances, wavs = load_eval_set(args.data, args.limit_utts)
    built = {s: build_system(s, model, args.models, weights_sha256) for s in systems}
    on = {"clean": ["clean"], "all": list(CONDITIONS), "none": []}[args.utmos]
    predictor = load_utmos() if on else None
    with Scorer(args.workers) as scorer:
        evaluation = Evaluation(
            utterances,
            wavs,
            scorer,
            args.results,
            device,
            args.weights,
            weights_sha256,
            on,
            predictor,
            args.overwrite,
        )
        for system, (codec, extra) in built.items():
            planned = [CONDITIONS[c] for c in PLAN[system] if c in wanted]
            if not planned:
                say(f"{system}: none of the requested conditions is in its plan")
                continue
            say(f"{evaluation.run_system(system, codec, extra, planned)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
