import importlib
import sys
import tomllib
from pathlib import Path

import pytest
import torch

import codec_channel

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.mark.parametrize(("platform", "expected"), [("darwin", False), ("linux", True)])
def test_mkldnn_is_switched_off_only_on_macos(monkeypatch, platform, expected):
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", True)
    monkeypatch.setattr(sys, "platform", platform)
    importlib.reload(codec_channel)
    assert torch.backends.mkldnn.enabled is expected


def test_every_command_points_to_a_function_that_exists():
    scripts = tomllib.loads(PYPROJECT.read_text())["project"]["scripts"]
    assert scripts
    for name, target in scripts.items():
        module, function = target.split(":")
        assert name.startswith("chan-")
        assert callable(getattr(importlib.import_module(module), function))
