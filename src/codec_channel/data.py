"""LibriSpeech manifests and the evaluation set."""

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
SUBSETS = ("train-clean-100", "dev-clean", "test-clean")
EVAL_SUBSET = "test-clean"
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
