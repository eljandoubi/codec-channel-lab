"""Download LibriSpeech subsets from OpenSLR and extract them under a data root."""

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE_URL = "https://www.openslr.org/resources/12/"
SUBSETS = ("train-clean-100", "dev-clean", "test-clean")
CHUNK_BYTES = 1 << 20
ALLOWED_SCHEMES = ("https://", "file://")


def check_url(url: str) -> None:
    if not url.startswith(ALLOWED_SCHEMES):
        raise ValueError(f"{url!r} must start with one of {ALLOWED_SCHEMES}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> dict[str, object]:
    """Stream url to destination through a .part file; return its size and SHA-256."""
    check_url(url)
    digest, size = hashlib.sha256(), 0
    part = destination.with_name(destination.name + ".part")
    try:
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            part.open("wb") as out,
        ):
            while chunk := response.read(CHUNK_BYTES):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)
    return {"url": url, "bytes": size, "sha256": digest.hexdigest()}


def member_is_safe(member: tarfile.TarInfo, root: Path) -> bool:
    """A regular file or a folder whose path stays inside root."""
    base = root.resolve()
    target = (base / member.name).resolve()
    return (target == base or base in target.parents) and (
        member.isfile() or member.isdir()
    )


def extract_archive(archive: Path, root: Path) -> int:
    """Extract a tar.gz under root, refusing a member that would leave root."""
    root.mkdir(parents=True, exist_ok=True)
    options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member_is_safe(member, root):
                raise ValueError(
                    f"{archive.name}: member {member.name!r} leaves {root} "
                    "or is not a plain file or folder"
                )
            tar.extract(member, root, **options)
            count += 1
    return count


def has_audio(root: Path, subset: str) -> bool:
    folder = root / "LibriSpeech" / subset
    return folder.is_dir() and next(folder.glob("*/*/*.flac"), None) is not None


def is_complete(root: Path, subset: str, record: dict[str, dict]) -> bool:
    """True when an extraction finished and was recorded; a lone file is not enough."""
    return "members" in record.get(subset, {}) and has_audio(root, subset)


def prepare(
    root: Path,
    subsets: tuple[str, ...] = SUBSETS,
    base_url: str = BASE_URL,
    keep_archives: bool = False,
) -> Path:
    """Download and extract each missing subset, and record what was downloaded."""
    root.mkdir(parents=True, exist_ok=True)
    record_path = root / "downloads.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    for subset in subsets:
        if is_complete(root, subset, record):
            print(f"{subset}: already extracted, skipped", flush=True)
            continue
        if has_audio(root, subset):
            raise ValueError(
                f"{root / 'LibriSpeech' / subset} holds audio but {record_path.name} "
                f"has no finished extraction of {subset}; it may be partial. "
                "Remove the folder to download the subset again."
            )
        archive = root / f"{subset}.tar.gz"
        if archive.exists():
            info = {
                "url": None,
                "bytes": archive.stat().st_size,
                "sha256": file_sha256(archive),
            }
        else:
            info = download(f"{base_url}{subset}.tar.gz", archive)
        info["members"] = extract_archive(archive, root)
        record[subset] = info
        record_path.write_text(json.dumps(record, indent=1) + "\n")
        if not keep_archives:
            archive.unlink()
        print(
            f"{subset}: {info['members']} members, sha256 {info['sha256']}", flush=True
        )
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="folder for LibriSpeech/"
    )
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument(
        "--base-url", default=BASE_URL, help="folder that holds the archives"
    )
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args(argv)
    print(prepare(args.root, tuple(args.subsets), args.base_url, args.keep_archives))
    return 0


if __name__ == "__main__":
    sys.exit(main())
