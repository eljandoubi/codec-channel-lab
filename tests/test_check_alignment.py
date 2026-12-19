import json

import numpy as np
import pytest

from codec_channel.codecs import InputOnly
from codec_channel.data import Utterance
from codec_channel.synthetic import voice_like


class Delay:
    """A stand-in codec that shifts its input by a fixed number of samples."""

    def __init__(self, shift):
        self.shift = shift

    def process(self, wav, condition, seed, pool=None):
        out = np.zeros_like(wav)
        if self.shift >= 0:
            out[self.shift :] = wav[: len(wav) - self.shift]
        else:
            out[: self.shift] = wav[-self.shift :]
        return out


@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(5)
    utterances = [
        Utterance(f"3000-1000-{i:04d}", "3000", "test-clean", 2.0) for i in range(2)
    ]
    return utterances, [voice_like(32000, rng) for _ in utterances]


@pytest.mark.parametrize("shift", [0, 7, -3, 105])
def test_the_measured_lag_is_the_shift_the_codec_applies(
    alignment_script, signals, shift
):
    utterances, wavs = signals
    lags = alignment_script.measure_lags(Delay(shift), utterances, wavs)
    assert lags == [shift] * 2


def test_the_input_reference_has_no_lag(alignment_script, signals):
    utterances, wavs = signals
    assert alignment_script.measure_lags(InputOnly(), utterances, wavs) == [0, 0]


def argv_for(tmp_path, smoke_root, *extra):
    argv = ["--data", str(smoke_root), "--models", str(tmp_path / "none")]
    argv += ["--out", str(tmp_path / "alignment.json"), "--weights", "random"]
    argv += ["--device", "cpu", "--n", "2"]
    return [*argv, *extra]


def test_the_command_writes_lags_per_system_and_names_what_it_could_not_run(
    alignment_script, tmp_path, smoke_root, capsys
):
    argv = argv_for(tmp_path, smoke_root, "--systems", "input", "enc3-ft")
    assert alignment_script.main(argv) == 0
    out = json.loads((tmp_path / "alignment.json").read_text())
    assert out["systems"]["input"] == {"lags_samples": [0, 0], "within_tolerance": True}
    assert "run chan-finetune" in out["systems"]["enc3-ft"]["not_run"]
    assert out["condition"] == "clean" and out["sample_rate"] == 16000
    assert out["tolerance_samples"] == 1 and out["weights"] == "random"
    assert len(out["utterances"]) == 2 and out["run"]["device"] == "cpu"
    printed = capsys.readouterr().out
    assert "input: lags [0, 0] samples, within tolerance" in printed
    assert str(tmp_path / "alignment.json") in printed


def test_a_lag_beyond_the_tolerance_fails_unless_only_a_report_is_asked_for(
    alignment_script, tmp_path, smoke_root, monkeypatch
):
    monkeypatch.setattr(alignment_script, "measure_lags", lambda *args: [5, 0])
    argv = argv_for(tmp_path, smoke_root, "--systems", "input", "--tolerance", "1")
    assert alignment_script.main(argv) == 1
    out = json.loads((tmp_path / "alignment.json").read_text())
    assert out["systems"]["input"]["within_tolerance"] is False
    assert alignment_script.main([*argv, "--report-only"]) == 0
    assert alignment_script.main([*argv[:-2], "--tolerance", "5"]) == 0
