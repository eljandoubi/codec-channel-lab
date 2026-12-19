"""Measure the delay between the input and the output of each codec."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from codec_channel.codecs import (
    WEIGHT_SOURCES,
    Codec,
    OpusUnavailable,
    choose_device,
    get_encodec,
    state_dict_sha256,
)
from codec_channel.conditions import CONDITIONS, pair_seed
from codec_channel.data import Utterance
from codec_channel.evaluate import BASE_SEED, build_system, load_eval_set
from codec_channel.metrics import SAMPLE_RATE, alignment_lag
from codec_channel.records import run_record, write_json

DEFAULT_SYSTEMS = (
    "enc1.5-repeat",
    "enc3-repeat",
    "enc6-repeat",
    "opus6",
    "opus12",
    "enc1.5-ft",
    "enc3-ft",
)


def measure_lags(
    codec: Codec, utterances: Sequence[Utterance], wavs: Sequence[np.ndarray]
) -> list[int]:
    """Delay in samples of the decoded signal after the input, one per utterance."""
    clean = CONDITIONS["clean"]
    return [
        alignment_lag(
            wav, codec.process(wav, clean, pair_seed(BASE_SEED, utt.id, clean))
        )
        for utt, wav in zip(utterances, wavs, strict=True)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="LibriSpeech root"
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/alignment.json"))
    parser.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS))
    parser.add_argument("--n", type=int, default=5, help="utterances to measure")
    parser.add_argument(
        "--tolerance", type=int, default=1, help="largest lag in samples"
    )
    parser.add_argument("--weights", choices=WEIGHT_SOURCES, default="pretrained")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="write the file, exit 0 whatever the lags",
    )
    args = parser.parse_args(argv)
    device = choose_device(args.device)
    model = get_encodec(args.weights, device)
    digest = state_dict_sha256(model.state_dict())
    utterances, wavs = load_eval_set(args.data, args.n)
    systems = {}
    for system in args.systems:
        try:
            codec, _ = build_system(system, model, args.models, digest)
        except (FileNotFoundError, OpusUnavailable) as error:
            systems[system] = {"not_run": str(error)}
            print(f"{system}: not run: {error}")
            continue
        lags = measure_lags(codec, utterances, wavs)
        ok = all(abs(lag) <= args.tolerance for lag in lags)
        systems[system] = {"lags_samples": lags, "within_tolerance": ok}
        print(
            f"{system}: lags {lags} samples, {'within' if ok else 'outside'} tolerance"
        )
    write_json(
        args.out,
        {
            "condition": "clean",
            "sample_rate": SAMPLE_RATE,
            "tolerance_samples": args.tolerance,
            "utterances": [u.id for u in utterances],
            "weights": args.weights,
            "weights_sha256": digest,
            "run": run_record(device),
            "systems": systems,
        },
    )
    print(args.out)
    failed = any(not v.get("within_tolerance", True) for v in systems.values())
    return 1 if failed and not args.report_only else 0


if __name__ == "__main__":
    sys.exit(main())
