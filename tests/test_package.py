import importlib
import sys

import pytest
import torch

import codec_channel


@pytest.mark.parametrize(("platform", "expected"), [("darwin", False), ("linux", True)])
def test_mkldnn_is_switched_off_only_on_macos(monkeypatch, platform, expected):
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", True)
    monkeypatch.setattr(sys, "platform", platform)
    importlib.reload(codec_channel)
    assert torch.backends.mkldnn.enabled is expected
