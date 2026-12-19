import pytest
import torch

from codec_channel import codecs as codecs_module
from codec_channel.codecs import OpusUnavailable, state_dict_sha256
from codec_channel.cost import cost_report, main
from codec_channel.records import read_json
from fake_opus import make_fake_lib

FAST = {"seconds": 1.0, "repeats": 1, "warmup": 0}


@pytest.fixture(scope="module")
def report(encodec_model):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(codecs_module, "load_opuslib", make_fake_lib)
        return cost_report(encodec_model, "cpu", **FAST)


def test_the_report_has_one_row_per_bitrate_with_the_spec_parameter_counts(report):
    assert list(report["encodec"]) == ["1.5", "3", "6"]
    for row in report["encodec"].values():
        # parameter counts of the 24 kHz model, from the spec
        assert row["encoder_parameters"] == 7_425_792
        assert row["decoder_parameters"] == 7_426_018
        assert row["quantizer_parameters"] == 0


@pytest.mark.parametrize(
    ("rate", "n_q"),
    [("1.5", 2), ("3", 4), ("6", 8)],
)
def test_codebook_floats_and_size_follow_the_hand_formula(report, rate, n_q):
    row = report["encodec"][rate]
    # n_q codebooks of 1024 entries of 128 floats; 4 bytes per float
    floats = n_q * 1024 * 128
    assert row["n_q"] == n_q and row["codebook_floats"] == floats
    expected_mb = (7_425_792 + 7_426_018 + floats) * 4 / 1e6
    assert row["size_mb_fp32"] == pytest.approx(expected_mb)


def test_the_networks_cost_the_same_at_every_bitrate_and_the_codebook_search_grows(
    report,
):
    rows = list(report["encodec"].values())
    assert len({r["encoder_network_gmac_per_second"] for r in rows}) == 1
    assert len({r["decoder_gmac_per_second"] for r in rows}) == 1
    whole = [r["encoder_gmac_per_second"] for r in rows]
    assert whole == sorted(whole) and len(set(whole)) == 3
    network = rows[0]["encoder_network_gmac_per_second"]
    for row in rows:
        search = row["n_q"] * 75 * 1024 * 128
        assert round((row["encoder_gmac_per_second"] - network) * 1e9) == search
    assert rows[0]["decoder_gmac_per_second"] > 0
    assert [r["bitrate_kbps"] for r in rows] == [1.5, 3.0, 6.0]


def test_real_time_factors_are_positive_for_cpu_and_cuda_only_when_it_is_there(
    report,
):
    for row in report["encodec"].values():
        assert row["rtf"]["cpu_1_thread"]["encode"] > 0
        assert row["rtf"]["cpu_1_thread"]["decode"] > 0
        assert row["rtf"]["cpu_1_thread"]["roundtrip_16k"] > 0
        assert ("cuda" in row["rtf"]) is False


def test_opus_is_timed_for_both_bitrates_when_the_library_loads(report):
    assert list(report["opus"]) == ["6", "12"]
    assert report["opus"]["6"]["encode"] > 0 and report["opus"]["12"]["decode"] > 0
    assert report["opus"]["6"]["roundtrip_16k"] > 0
    settings = report["opus"]["12"]["encoder_settings"]
    assert settings["bitrate_bps"] is None or settings["inband_fec"] == 0
    assert settings["dtx"] == 0 and settings["libopus"] == "unknown"


def test_a_missing_libopus_is_reported_with_its_reason(encodec_model, monkeypatch):
    def missing():
        raise OpusUnavailable("libopus is not installed")

    monkeypatch.setattr(codecs_module, "load_opuslib", missing)
    result = cost_report(encodec_model, "cpu", **FAST)
    assert result["opus"] == {"available": False, "reason": "libopus is not installed"}
    assert list(result["encodec"]) == ["1.5", "3", "6"]


def test_the_command_writes_the_report_with_the_device_versions_and_load(
    tmp_path, capsys, monkeypatch, encodec_model
):
    monkeypatch.setattr(codecs_module, "load_opuslib", make_fake_lib)
    out = tmp_path / "results" / "cost.json"
    argv = ["--out", str(out), "--weights", "random", "--device", "cpu"]
    argv += ["--seconds", "1", "--repeats", "1", "--warmup", "0"]
    assert main(argv) == 0
    assert capsys.readouterr().out.strip() == str(out)
    result = read_json(out)
    assert result["run"]["device"] == "cpu" and result["run"]["gpu"] is None
    assert result["run"]["versions"]["torch"] == torch.__version__
    assert len(result["load_average"]) == 3 and min(result["load_average"]) >= 0
    assert result["weights"] == "random"
    assert result["weights_sha256"] == state_dict_sha256(encodec_model.state_dict())
    assert result["timing"] == {
        "seconds": 1.0,
        "repeats": 1,
        "warmup": 0,
        "cpu_threads": 1,
    }
    assert result["encodec"]["3"]["decoder_parameters"] == 7_426_018
