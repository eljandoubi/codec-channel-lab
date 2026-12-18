"""LibriSpeech manifests and the evaluation set."""

import hashlib
import itertools
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from codec_channel.channel import stable_seed

SAMPLE_RATE = 16000
SUBSETS = ("train-clean-100", "dev-clean", "test-clean")
EVAL_SUBSET = "test-clean"
PURPOSE_SUBSET = {"train": "train-clean-100", "valid": "dev-clean", "eval": EVAL_SUBSET}
ID_PATTERN = re.compile(r"(\d+)-(\d+)-(\d+)")


@dataclass(frozen=True)
class Utterance:
    id: str
    speaker: str
    subset: str
    duration: float

    def __post_init__(self) -> None:
        m = ID_PATTERN.fullmatch(self.id)
        if m is None or m.group(1) != self.speaker:
            raise ValueError(f"id {self.id!r} is not <speaker>-<chapter>-<number>")

    @property
    def chapter(self) -> str:
        return self.id.split("-")[1]

    @property
    def n_samples(self) -> int:
        return round(self.duration * SAMPLE_RATE)

    @property
    def path(self) -> str:
        """Path relative to the data root."""
        parts = ("LibriSpeech", self.subset, self.speaker, self.chapter)
        return "/".join((*parts, f"{self.id}.flac"))


def ids_sha256(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted ids joined by newlines."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def build_manifest(root: Path, subset: str) -> list[Utterance]:
    """List the flac files of ROOT/LibriSpeech/<subset>, sorted by id."""
    base = Path(root) / "LibriSpeech" / subset
    paths = sorted(base.glob("*/*/*.flac"))
    if not paths:
        raise FileNotFoundError(f"no flac files under {base}")
    utterances = []
    for path in paths:
        info = sf.info(path)
        if (info.samplerate, info.channels) != (SAMPLE_RATE, 1):
            raise ValueError(f"{path.name} is not mono at {SAMPLE_RATE} Hz")
        duration = round(info.frames / info.samplerate, 6)
        utt = Utterance(path.stem, path.parent.parent.name, subset, duration)
        if path.parent.name != utt.chapter:
            raise ValueError(f"{path.name} sits in the wrong chapter folder")
        utterances.append(utt)
    return sorted(utterances, key=lambda u: u.id)


def write_manifest(root: Path, subset: str, utterances: Sequence[Utterance]) -> Path:
    """Write ROOT/manifest_<subset>.json with the id digest and return its path."""
    if any(u.subset != subset for u in utterances):
        raise ValueError(f"manifest of {subset} holds utterances of another subset")
    payload = {
        "subset": subset,
        "n_utterances": len(utterances),
        "ids_sha256": ids_sha256(u.id for u in utterances),
        "utterances": [
            {
                "id": u.id,
                "speaker": u.speaker,
                "subset": u.subset,
                "duration": u.duration,
            }
            for u in utterances
        ],
    }
    path = Path(root) / f"manifest_{subset}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path


def read_manifest(path: Path) -> list[Utterance]:
    """Read a manifest and check its count and id digest."""
    payload = json.loads(Path(path).read_text())
    utterances = [Utterance(**row) for row in payload["utterances"]]
    if len(utterances) != payload["n_utterances"]:
        raise ValueError(f"{path}: the utterance count does not match the list")
    if ids_sha256(u.id for u in utterances) != payload["ids_sha256"]:
        raise ValueError(f"{path}: the id digest does not match the list")
    return utterances


def load_manifest(root: Path, subset: str) -> list[Utterance]:
    """Read ROOT/manifest_<subset>.json if it exists, else walk the tree."""
    path = Path(root) / f"manifest_{subset}.json"
    return read_manifest(path) if path.exists() else build_manifest(root, subset)


@dataclass(frozen=True)
class AuditReport:
    speakers: dict[str, list[str]]
    ids: dict[str, list[str]]
    eval_ids: list[str]
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def duplicates(values: Iterable[str]) -> list[str]:
    """The values that occur more than once, sorted."""
    return sorted(v for v, count in Counter(values).items() if count > 1)


def audit_split(
    manifests: Mapping[str, Sequence[Utterance]], eval_set: Sequence[Utterance]
) -> AuditReport:
    """Check that subsets share no speaker or id and eval_set sits in test-clean."""
    problems = []
    ids = {s: sorted(u.id for u in us) for s, us in manifests.items()}
    speakers = {
        s: sorted({u.speaker for u in us}, key=int) for s, us in manifests.items()
    }
    for subset, utterances in manifests.items():
        problems += [
            f"{subset}: id {i} is listed twice" for i in duplicates(ids[subset])
        ]
        problems += [
            f"{subset}: {u.id} carries the subset label {u.subset}"
            for u in utterances
            if u.subset != subset
        ]
    for first, second in itertools.combinations(manifests, 2):
        shared_speakers = set(speakers[first]) & set(speakers[second])
        shared_ids = set(ids[first]) & set(ids[second])
        problems += [
            f"speaker {s} is in {first} and {second}" for s in sorted(shared_speakers)
        ]
        problems += [f"id {i} is in {first} and {second}" for i in sorted(shared_ids)]
    listed = set(ids.get(EVAL_SUBSET, ()))
    for u in eval_set:
        if u.subset != EVAL_SUBSET:
            problems.append(
                f"evaluation file {u.id} is in {u.subset}, not {EVAL_SUBSET}"
            )
        elif u.id not in listed:
            problems.append(
                f"evaluation file {u.id} is not in the {EVAL_SUBSET} manifest"
            )
    eval_ids = sorted(u.id for u in eval_set)
    problems += [f"evaluation file {i} is listed twice" for i in duplicates(eval_ids)]
    return AuditReport(speakers, ids, eval_ids, problems)


def format_audit(report: AuditReport, all_ids: bool = False) -> str:
    """Speakers and id digest of each subset, the evaluation ids and the verdict."""
    lines = []
    for subset, speakers in report.speakers.items():
        ids = report.ids[subset]
        lines.append(
            f"{subset}: {len(speakers)} speakers, {len(ids)} utterances, "
            f"ids sha256 {ids_sha256(ids)}"
        )
        lines.append("  speakers: " + " ".join(speakers))
        if all_ids:
            lines.append("  ids: " + " ".join(ids))
    lines.append(
        f"evaluation set: {len(report.eval_ids)} utterances, "
        f"ids sha256 {ids_sha256(report.eval_ids)}"
    )
    lines.append("  ids: " + " ".join(report.eval_ids))
    lines += [f"PROBLEM {p}" for p in report.problems]
    lines.append(
        "OK" if report.ok else f"FAILED with {len(report.problems)} problem(s)"
    )
    return "\n".join(lines)


def select_eval_set(
    manifest: Sequence[Utterance],
    n: int = 80,
    min_seconds: float = 3.0,
    max_seconds: float = 8.0,
    per_speaker: int = 2,
    seed: int = 0,
) -> list[Utterance]:
    """Pick up to n test-clean utterances, at most per_speaker for each speaker."""
    if any(u.subset != EVAL_SUBSET for u in manifest):
        raise ValueError(f"the evaluation set is drawn from {EVAL_SUBSET} only")
    by_speaker: dict[str, list[Utterance]] = {}
    for u in sorted(manifest, key=lambda u: u.id):
        if min_seconds <= u.duration <= max_seconds:
            by_speaker.setdefault(u.speaker, []).append(u)
    speakers = sorted(by_speaker)
    rng = np.random.default_rng(seed)
    chosen: list[Utterance] = []
    for i in rng.permutation(len(speakers)):
        pool = by_speaker[speakers[i]]
        picks = rng.choice(len(pool), size=min(per_speaker, len(pool)), replace=False)
        chosen.extend(pool[j] for j in sorted(picks))
        if len(chosen) >= n:
            break
    return sorted(chosen[:n], key=lambda u: u.id)


class SplitError(ValueError):
    """A file was requested for a purpose that its subset does not serve."""


def check_split(utterance: Utterance, purpose: str) -> None:
    """Raise SplitError unless the utterance may be read for the purpose."""
    if purpose not in PURPOSE_SUBSET:
        raise ValueError(
            f"unknown purpose {purpose!r}, use one of {list(PURPOSE_SUBSET)}"
        )
    allowed = PURPOSE_SUBSET[purpose]
    if utterance.subset != allowed:
        raise SplitError(
            f"refusing to read {utterance.id} ({utterance.subset}) for {purpose}: "
            f"{purpose} reads {allowed} only"
        )


def read_audio(
    root: Path, utterance: Utterance, purpose: str, start: int = 0, frames: int = -1
) -> np.ndarray:
    """Read frames samples from sample start as mono float32 at 16 kHz."""
    check_split(utterance, purpose)
    wav, rate = sf.read(
        Path(root) / utterance.path, start=start, frames=frames, dtype="float32"
    )
    if rate != SAMPLE_RATE:
        raise ValueError(
            f"{utterance.id} is sampled at {rate} Hz, not {SAMPLE_RATE} Hz"
        )
    if wav.ndim != 1:
        raise ValueError(f"{utterance.id} has {wav.shape[1]} channels, not one")
    return wav


@dataclass(frozen=True)
class Crop:
    utterance: Utterance
    start: int
    length: int


class CropSampler:
    """Fixed-length crops from the long enough utterances of one manifest."""

    def __init__(
        self, manifest: Sequence[Utterance], purpose: str, crop_seconds: float = 1.0
    ) -> None:
        for u in manifest:
            check_split(u, purpose)
        self.length = round(crop_seconds * SAMPLE_RATE)
        self.pool = sorted(
            (u for u in manifest if u.n_samples >= self.length), key=lambda u: u.id
        )
        if not self.pool:
            raise ValueError(f"no utterance is as long as {crop_seconds} s")

    def draw(self, n: int, *key: str | int) -> list[Crop]:
        """n crops drawn with a generator seeded by key."""
        rng = np.random.default_rng(stable_seed(*key))
        picks = rng.choice(len(self.pool), size=n, replace=len(self.pool) < n)
        crops = []
        for i in picks:
            u = self.pool[i]
            start = int(rng.integers(0, u.n_samples - self.length + 1))
            crops.append(Crop(u, start, self.length))
        return crops

    def batch(self, seed: int, step: int, batch_size: int = 16) -> list[Crop]:
        """The crops of one training step, a function of the pool, seed and step."""
        return self.draw(batch_size, "batch", seed, step)

    def fixed(self, n: int = 64, seed: int = 0) -> list[Crop]:
        """A fixed set of crops, for validation: a function of the pool and the seed."""
        return self.draw(n, "fixed", seed)


def load_crops(root: Path, crops: Sequence[Crop], purpose: str) -> np.ndarray:
    """Read the crops into an array of shape (len(crops), length), float32."""
    rows = [read_audio(root, c.utterance, purpose, c.start, c.length) for c in crops]
    if any(len(row) != c.length for row, c in zip(rows, crops, strict=True)):
        raise ValueError("a crop reaches past the end of its file")
    return np.stack(rows)
