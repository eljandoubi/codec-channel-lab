"""What a result file records about its run, and how result files are written."""

import json
import math
import os
import platform
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

SOURCE_ROOT = Path(__file__).resolve().parent
COMMIT_ENV = "CODEC_CHANNEL_COMMIT"
TRACKED_PATHS = (":/src", ":/scripts", ":/pyproject.toml")
LIBRARIES = (
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "soundfile",
    "encodec",
    "pesq",
    "pystoi",
    "opuslib",
    "matplotlib",
)


def git_output(root: Path, *args: str) -> str | None:
    """Standard output of a git command run in root, None when it fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state(root: Path = SOURCE_ROOT) -> dict[str, Any]:
    """The commit of the sources, and whether src or scripts differ from it."""
    commit = git_output(root, "rev-parse", "HEAD")
    if commit is None:
        return {"commit": os.environ.get(COMMIT_ENV, "unknown"), "dirty": None}
    changes = git_output(root, "status", "--porcelain", "--", *TRACKED_PATHS)
    return {"commit": commit, "dirty": bool(changes)}


def library_versions() -> dict[str, str | None]:
    """Installed version of each library the results depend on, None if missing."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_name() -> str | None:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def run_record(device: str) -> dict[str, Any]:
    """Commit, library versions, device and GPU name of the running process."""
    return {
        **git_state(),
        "versions": library_versions(),
        "platform": platform.platform(),
        "device": device,
        "gpu": gpu_name(),
        "cuda": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
    }


def to_jsonable(value: Any) -> Any:
    """Plain Python for json: nan becomes null, inf becomes the string "inf"."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def float_array(values: list[Any]) -> np.ndarray:
    """Floats from a json list: null is nan and "inf" is infinity."""
    return np.array([np.nan if v is None else float(v) for v in values])


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write the payload next to path and rename it, so a crash leaves the old file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(payload), indent=1, allow_nan=False) + "\n"
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w") as file:
            file.write(text)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dictionaries as one dictionary with dotted keys."""
    if not isinstance(value, dict) or not value:
        return {prefix: value}
    flat: dict[str, Any] = {}
    for key, item in value.items():
        flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def diff_settings(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """One line per key whose value differs or is missing on one side."""
    a, b = flatten(old), flatten(new)
    missing = "(missing)"
    return [
        f"{key}: {a.get(key, missing)} -> {b.get(key, missing)}"
        for key in sorted(a.keys() | b.keys())
        if a.get(key, missing) != b.get(key, missing)
    ]
