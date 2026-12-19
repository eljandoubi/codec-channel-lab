"""Write a small LibriSpeech-shaped tree of synthetic flac files."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import soundfile as sf

from codec_channel.synthetic import voice_like

SAMPLE_RATE = 16000
DEFAULT_SPEAKERS = {"train-clean-100": 6, "dev-clean": 3, "test-clean": 10}
FIRST_SPEAKER = {"train-clean-100": 100, "dev-clean": 2000, "test-clean": 3000}
FIRST_CHAPTER = 1000


def make_tree(
    root: Path,
    seed: int = 0,
    speakers: Mapping[str, int] | None = None,
    chapters: int = 2,
    utts_per_chapter: int = 2,
    seconds: tuple[float, float] = (3.0, 8.0),
) -> Path:
    """Write ROOT/LibriSpeech/<subset>/<speaker>/<chapter>/<id>.flac and return ROOT."""
    counts = DEFAULT_SPEAKERS if speakers is None else speakers
    rng = np.random.default_rng(seed)
    for subset, n_speakers in counts.items():
        for s in range(n_speakers):
            speaker = FIRST_SPEAKER[subset] + s
            for c in range(chapters):
                chapter = FIRST_CHAPTER + c
                folder = (
                    Path(root) / "LibriSpeech" / subset / str(speaker) / str(chapter)
                )
                folder.mkdir(parents=True, exist_ok=True)
                for u in range(utts_per_chapter):
                    n = int(rng.uniform(*seconds) * SAMPLE_RATE)
                    name = f"{speaker}-{chapter}-{u:04d}.flac"
                    wav = voice_like(n, rng, SAMPLE_RATE)
                    sf.write(folder / name, wav, SAMPLE_RATE, format="FLAC")
    return Path(root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder that will hold LibriSpeech/")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(make_tree(args.root, seed=args.seed))


if __name__ == "__main__":
    main()
