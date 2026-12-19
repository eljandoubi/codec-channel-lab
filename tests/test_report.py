import copy
import re
import shutil

import numpy as np
import pytest

from codec_channel import report
from codec_channel.channel import n_packets
from codec_channel.codecs import EncodecCodec
from codec_channel.conditions import CONDITIONS, pair_seed
from codec_channel.evaluate import load_eval_set
from codec_channel.records import write_json
from codec_channel.report import (
    Results,
    cost_table,
    decode_examples,
    figures_main,
    loss_curves,
    notes,
    pareto,
    render,
    report_main,
    spectrograms,
)

UTTERANCES = [f"{s}-1-{n:04d}" for s in (11, 22, 33) for n in (0, 1)]
SPEAKERS = [u.split("-")[0] for u in UTTERANCES]
COMMIT = "a" * 40


def entry(cid, pesq, stoi=0.8, si_sdr=5.0, utmos=None, kbps=3.0, lost=0):
    def column(value):
        return list(value) if isinstance(value, list) else [value] * 6

    return {
        "condition": {"id": cid, "kind": "x", "params": {}},
        "seconds": 1.0,
        "codec_seconds": 0.5,
        "utterances": UTTERANCES,
        "speakers": SPEAKERS,
        "pesq": column(pesq),
        "stoi": column(stoi),
        "si_sdr": column(si_sdr),
        "utmos": utmos,
        "kbps": column(kbps),
        "n_packets": [100] * 6,
        "n_lost": [lost] * 6,
        "session": 0,
    }


def write_eval(folder, system, conditions, nominal=3.0, commit=COMMIT, **override):
    settings = {
        "system": system,
        "kbps_nominal": nominal,
        "n_utterances": 6,
        "n_speakers": 3,
        "eval_ids_sha256": "ids",
        "base_seed": 0,
        "packet_ms": 40,
        "weights": "pretrained",
        "weights_sha256": "w",
        **override,
    }
    run = {"commit": commit, "dirty": False}
    payload = {
        "system": system,
        "settings": settings,
        "sessions": [{"run": run}],
        "conditions": conditions,
    }
    write_json(folder / f"eval_{system}.json", payload)


def write_finetune(folder, name, damage, loss_curve, best, **override):
    settings = {"name": name, "damage": damage, "mixture": [], "steps": 6, "lr": 1e-4}
    payload = {
        "name": name,
        "settings": {**settings, "weights": "pretrained", **override},
        "validation": {"curve": loss_curve, "best_loss": best, "best_step": 3},
        "crops_sha256": "crops",
        "decoder_sha256": f"dec-{name}",
        "sessions": [{"run": {"commit": COMMIT, "dirty": False}}],
    }
    write_json(folder / f"finetune_{name}.json", payload)


@pytest.fixture
def folder(tmp_path):
    ref = [4.64] * 6
    write_eval(
        tmp_path,
        "input",
        {
            "clean": entry("clean", ref, 1.0, float("inf"), kbps=None),
            "white10": entry("white10", 2.0, 0.6, 10.0, kbps=None),
        },
        nominal=None,
    )
    write_eval(
        tmp_path,
        "enc3-repeat",
        {
            "clean": entry("clean", [3, 3, 4, 4, 5, 5], 0.9, 12.0, utmos=[3.0] * 6),
            "loss20": entry("loss20", 2.0, 0.7, 2.0, lost=20),
        },
    )
    write_eval(tmp_path, "enc3-zero", {"loss20": entry("loss20", 1.5, 0.65)})
    write_eval(tmp_path, "enc3-interp", {"loss20": entry("loss20", 2.2, 0.72)})
    write_eval(
        tmp_path,
        "enc3-ft",
        {
            "clean": entry("clean", [3, 3, 4, 4, 5, 5], 0.9, 12.0),
            "loss20": entry("loss20", 2.5, 0.75),
        },
        decoder_sha256="dec-ft_nq4",
    )
    write_eval(
        tmp_path,
        "enc3-ftclean",
        {"loss20": entry("loss20", 2.0, 0.7)},
        decoder_sha256="dec-ftclean_nq4",
    )
    write_eval(
        tmp_path,
        "opus6",
        {"clean": entry("clean", 3.5, 0.9, 11.0, kbps=5.9)},
        nominal=6.0,
    )
    return tmp_path


def rows_of(text, title):
    """The table rows that follow a title line, as lists of cells."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    rows = []
    for line in lines[start:]:
        if line.startswith("| ") and not line.startswith("| ---"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif rows and not line.startswith("|"):
            break
    return rows


def row(rows, name):
    return next(r for r in rows if r[0] == name)


def test_the_clean_table_gives_means_with_intervals_and_the_speaker_count(folder):
    rows = rows_of(render(Results(folder)), "## 1. Clean channel")
    assert rows[0] == [
        "system",
        "kbps",
        "PESQ",
        "STOI",
        "SI-SDR (dB)",
        "UTMOS",
        "speakers",
    ]
    cells = row(rows, "enc3-repeat")
    assert cells[1] == "3"
    match = re.fullmatch(r"4\.00 \[(\d\.\d\d), (\d\.\d\d)\]", cells[2])
    assert match and 3.0 <= float(match[1]) <= 4.0 <= float(match[2]) <= 5.0
    assert cells[3].startswith("0.900 [") and cells[4].startswith("12.0 [")
    assert cells[5] == "3.00 [3.00, 3.00]" and cells[6] == "3/3"


def test_an_exact_copy_has_infinite_sdr_and_the_input_row_has_no_bitrate(folder):
    rows = rows_of(render(Results(folder)), "## 1. Clean channel")
    cells = row(rows, "input")
    assert cells[1] == "n/a" and cells[2] == "4.64 [4.64, 4.64]"
    assert cells[3] == "1.000 [1.000, 1.000]" and cells[4] == "inf"


def test_opus_shows_its_measured_bitrate_next_to_the_nominal_one(folder):
    cells = row(rows_of(render(Results(folder)), "## 1. Clean channel"), "opus6")
    assert cells[1] == "5.90 (nominal 6)"


def test_a_piece_that_was_not_run_says_not_run_and_never_prints_a_zero(folder):
    text = render(Results(folder))
    cells = row(rows_of(text, "## 1. Clean channel"), "enc1.5-repeat")
    assert cells[1:] == ["not run"] * 6
    assert row(rows_of(text, "## 1. Clean channel"), "enc3-ftclean")[2] == "not run"


def test_utmos_that_was_not_scored_says_not_run(folder):
    cells = row(rows_of(render(Results(folder)), "## 1. Clean channel"), "enc3-ft")
    assert cells[5] == "not run"


def test_frozen_modes_without_loss_say_same_as_repeat_in_the_loss_tables(folder):
    rows = rows_of(render(Results(folder)), "Mean PESQ by loss rate")
    zero = row(rows, "enc3-zero")
    assert zero[1] == "same as repeat"
    assert zero[4] == "1.50"
    assert row(rows, "enc3-interp")[4] == "2.20"
    assert (
        row(rows, "enc3-repeat")[1] == "4.00" and row(rows, "enc3-repeat")[4] == "2.00"
    )
    assert row(rows, "enc3-ftclean")[2] == "not run"
    assert rows[0] == ["system", "0%", "5%", "10%", "20%", "30%", "50%"]


def test_the_paired_table_reports_signed_differences_with_the_speakers_drawn(folder):
    text = render(Results(folder))
    rows = rows_of(text, "enc3-ft, PESQ")
    assert rows[0] == [
        "condition",
        "ft - repeat",
        "ft - interp",
        "ft - ftclean",
        "speakers",
    ]
    loss20 = row(rows, "loss20")
    assert loss20[1] == "+0.50 [+0.50, +0.50]"
    assert loss20[2] == "+0.30 [+0.30, +0.30]"
    assert loss20[3] == "+0.50 [+0.50, +0.50]"
    assert loss20[4] == "3"
    clean = row(rows, "clean")
    assert clean[1] == "+0.00 [+0.00, +0.00]" and clean[2] == "same as repeat"
    assert clean[3] == "not run"
    assert row(rows, "ber1e-2")[1:4] == ["not run", "same as repeat", "not run"]


def test_a_score_that_is_missing_for_a_whole_speaker_is_drawn_from_two_speakers(
    tmp_path,
):
    pesq = [None, None, 4.0, 4.0, 5.0, 5.0]
    write_eval(tmp_path, "enc3-repeat", {"clean": entry("clean", pesq)})
    cells = row(
        rows_of(render(Results(tmp_path)), "## 1. Clean channel"), "enc3-repeat"
    )
    assert cells[6] == "2/3"
    assert cells[2].startswith("4.50 [")


def test_a_metric_that_could_not_score_anything_is_undefined_not_zero(tmp_path):
    write_eval(tmp_path, "enc3-repeat", {"clean": entry("clean", [None] * 6)})
    cells = row(
        rows_of(render(Results(tmp_path)), "## 1. Clean channel"), "enc3-repeat"
    )
    assert cells[2] == "undefined" and cells[6] == "0/3"


def test_an_empty_folder_gives_tables_where_every_cell_is_not_run(tmp_path):
    text = render(Results(tmp_path))
    assert "## 6. Cost\n\nnot run" in text
    assert not notes(Results(tmp_path))
    cells = row(rows_of(text, "## 1. Clean channel"), "opus6")
    assert cells[1:] == ["not run"] * 6


def test_random_weights_are_announced_before_any_number(folder):
    write_eval(folder, "opus12", {"clean": entry("clean", 3.0)}, weights="random")
    text = render(Results(folder))
    first = text.splitlines()
    assert first[0] == "# Tables"
    assert "random-weight model" in text.split("## 1.")[0]
    assert "eval_opus12" in text.split("## 1.")[0]


def test_settings_that_differ_between_files_are_listed_with_their_values(folder):
    write_eval(folder, "opus12", {"clean": entry("clean", 3.0)}, n_utterances=5)
    found = notes(Results(folder))
    assert len(found) == 1
    assert "n_utterances" in found[0] and "opus12" in found[0] and "5" in found[0]


def test_files_from_different_commits_and_dirty_trees_are_flagged(folder):
    write_eval(folder, "opus12", {"clean": entry("clean", 3.0)}, commit="b" * 40)
    found = notes(Results(folder))
    assert any("different commits" in n and "bbbbbbbbbb" in n for n in found)
    payload = Results(folder).eval["opus12"]
    payload["sessions"][0]["run"]["dirty"] = True
    write_json(folder / "eval_opus12.json", payload)
    assert any("uncommitted changes" in n for n in notes(Results(folder)))


def test_a_commit_run_with_and_without_a_git_folder_is_named_once(folder):
    write_eval(folder, "opus12", {"clean": entry("clean", 3.0)}, commit="b" * 40)
    write_eval(folder, "opus6", {"clean": entry("clean", 3.5)}, commit="b" * 40)
    payload = Results(folder).eval["opus6"]
    payload["sessions"][0]["run"]["dirty"] = None
    write_json(folder / "eval_opus6.json", payload)
    (note,) = [n for n in notes(Results(folder)) if "different commits" in n]
    assert note.count("bbbbbbbbbb") == 1


def test_the_fine_tune_and_its_control_must_share_settings_and_crops(folder):
    curve = [{"step": 0, "loss": 1.0}, {"step": 3, "loss": 0.5}]
    write_finetune(folder, "ft_nq4", "mixture", curve, 0.5)
    write_finetune(folder, "ftclean_nq4", "none", curve, 0.5, lr=2e-4)
    found = notes(Results(folder))
    assert any("different settings: lr" in n for n in found)
    payload = Results(folder).finetune["ftclean_nq4"]
    payload["crops_sha256"] = "other"
    write_json(folder / "finetune_ftclean_nq4.json", payload)
    assert any("did not train on the same crops" in n for n in notes(Results(folder)))


def test_a_best_validation_loss_above_the_untrained_decoder_is_flagged(folder):
    curve = [{"step": 0, "loss": 0.4}, {"step": 3, "loss": 0.5}]
    write_finetune(folder, "ft_nq4", "mixture", curve, 0.5)
    found = notes(Results(folder))
    assert any("ft_nq4" in n and "not below the untrained decoder" in n for n in found)


def test_an_evaluation_made_with_another_decoder_than_the_one_reported_is_flagged(
    folder,
):
    curve = [{"step": 0, "loss": 1.0}, {"step": 3, "loss": 0.5}]
    write_finetune(folder, "ft_nq4", "mixture", curve, 0.5)
    assert not any("another decoder" in n for n in notes(Results(folder)))
    write_finetune(folder, "ftclean_nq4", "none", curve, 0.5)
    payload = Results(folder).finetune["ftclean_nq4"]
    payload["decoder_sha256"] = "changed"
    write_json(folder / "finetune_ftclean_nq4.json", payload)
    found = notes(Results(folder))
    assert any("eval_enc3-ftclean used another decoder" in n for n in found)


COST = {
    "encodec": {
        "3": {
            "encoder_parameters": 7_425_792,
            "decoder_parameters": 7_426_018,
            "codebook_floats": 524_288,
            "encoder_gmac_per_second": 1.5,
            "decoder_gmac_per_second": 1.25,
            "size_mb_fp32": 60.5,
            "rtf": {
                "cpu_1_thread": {"encode": 0.2, "decode": 0.25, "roundtrip_16k": 0.5}
            },
        }
    },
    "opus": {"available": False, "reason": "libopus is missing"},
}


def test_the_cost_table_lists_counts_timings_and_the_reason_opus_was_not_timed(folder):
    write_json(folder / "cost.json", COST)
    text = cost_table(Results(folder))
    cells = row(rows_of(text, "| model"), "enc3")
    assert cells[2:5] == ["7,425,792", "7,426,018", "524,288"]
    assert cells[5:7] == ["1.50", "1.25"]
    assert cells[7:10] == ["0.200", "0.250", "0.500"]
    assert cells[10:] == ["60.5", "4.00"]
    assert row(rows_of(text, "| model"), "opus6")[7:10] == ["not run"] * 3
    assert "RTF round trip 16 kHz (CPU, 1 thread)" in text
    assert "Opus was not timed: libopus is missing" in text
    assert "cuda" not in text


def test_cuda_columns_appear_only_when_a_cuda_timing_exists(folder):
    cost = copy.deepcopy(COST)
    cost["encodec"]["3"]["rtf"]["cuda"] = {
        "encode": 0.01,
        "decode": 0.02,
        "roundtrip_16k": 0.03,
    }
    write_json(folder / "cost.json", cost)
    text = cost_table(Results(folder))
    assert "RTF encode (cuda)" in text and "RTF round trip 16 kHz (cuda)" in text
    assert row(rows_of(text, "| model"), "enc3")[-3:] == ["0.0100", "0.0200", "0.0300"]


def test_the_command_prints_the_tables_and_writes_them_to_a_file(folder, capsys):
    assert report_main(["--results", str(folder)]) == 0
    printed = capsys.readouterr().out
    assert printed == (folder / "tables.md").read_text() + "\n"
    elsewhere = folder / "other.md"
    report_main(["--results", str(folder), "--out", str(elsewhere)])
    assert elsewhere.read_text().startswith("# Tables")


def is_png(path):
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_curve_and_pareto_figures_are_small_pngs(folder):
    write_json(folder / "cost.json", COST)
    results = Results(folder)
    for make, name in ((loss_curves, "loss_curves.png"), (pareto, "pareto.png")):
        path = make(results, folder / name)
        assert is_png(path) and path.stat().st_size < 300_000


def test_the_speed_figure_places_each_timed_codec_by_round_trip_and_clean_pesq(folder):
    write_json(folder / "cost.json", COST)
    assert report.pareto_points(Results(folder)) == [("enc3", 0.5, 4.0)]
    cost = copy.deepcopy(COST)
    cost["opus"] = {
        rate: {"encode": 0.1, "decode": 0.05, "roundtrip_16k": 0.07}
        for rate in ("6", "12")
    }
    write_json(folder / "cost.json", cost)
    points = report.pareto_points(Results(folder))
    assert points == [("enc3", 0.5, 4.0), ("opus6", 0.07, 3.5)]
    assert is_png(pareto(Results(folder), folder / "p.png"))


def test_every_line_of_the_loss_figure_has_its_own_style():
    keys = ("color", "linestyle", "marker")
    systems = report.LOSS_SYSTEMS
    styles = [tuple(report.line_style(s)[k] for k in keys) for s in systems]
    assert len(set(styles)) == len(systems)


def test_the_figures_of_an_empty_folder_say_not_run_instead_of_drawing_zeros(tmp_path):
    results = Results(tmp_path)
    for make, name in ((loss_curves, "a.png"), (pareto, "b.png")):
        path = make(results, tmp_path / name)
        assert is_png(path)


def test_a_figure_that_cannot_be_made_small_enough_is_refused(folder, monkeypatch):
    monkeypatch.setattr(report, "MAX_PNG_BYTES", 100)
    with pytest.raises(ValueError, match="is over 100 bytes"):
        loss_curves(Results(folder), folder / "big.png")


def test_the_spectrogram_figure_marks_a_missing_signal_as_not_run(tmp_path):
    rng = np.random.default_rng(0)
    examples = {
        "clean": rng.standard_normal(16000).astype(np.float32) * 0.1,
        "enc3-repeat": rng.standard_normal(16000).astype(np.float32) * 0.1,
        "enc3-ft": "models/ft_nq4/best.pt is missing: run chan-finetune first",
        "opus6": "opuslib cannot be loaded",
    }
    path = spectrograms(examples, tmp_path / "s.png")
    assert is_png(path) and path.stat().st_size < 300_000


@pytest.fixture
def models(runs, tmp_path):
    target = tmp_path / "models"
    shutil.copytree(runs["folder"] / "models" / "ft", target / "ft_nq4")
    return target


def test_the_decoded_examples_use_the_evaluation_seed_and_the_fine_tuned_decoder(
    smoke_root, models, encodec_model
):
    examples = decode_examples(models, smoke_root, "random", "cpu", None)
    utterances, wavs = load_eval_set(smoke_root, 80)
    first = utterances[0]
    assert list(examples)[0] == f"clean {first.id}"
    assert np.array_equal(examples[f"clean {first.id}"], wavs[0])
    condition = CONDITIONS["loss20"]
    seed = pair_seed(0, first.id, condition)
    expected = EncodecCodec(encodec_model, 4, "repeat").process(
        wavs[0], condition, seed, wavs[1:]
    )
    assert np.array_equal(examples["enc3-repeat, 20% packet loss"], expected)
    mask = condition.loss_mask(n_packets(len(wavs[0])), seed)
    assert mask.any()
    ft = examples["enc3-ft, 20% packet loss"]
    assert isinstance(ft, np.ndarray) and ft.shape == wavs[0].shape
    assert not np.array_equal(ft, expected)
    assert isinstance(examples["opus6, 20% packet loss"], np.ndarray | str)


def test_an_utterance_outside_the_evaluation_set_is_refused(smoke_root, models):
    with pytest.raises(ValueError, match="not in the evaluation set"):
        decode_examples(models, smoke_root, "random", "cpu", "1-2-3")


def test_the_example_comes_from_the_smaller_evaluation_set_when_one_is_asked(
    smoke_root, models
):
    full, _ = load_eval_set(smoke_root, 80)
    small, wavs = load_eval_set(smoke_root, 4)
    assert len(small) < len(full)
    left_out = next(u.id for u in full if u.id not in {s.id for s in small})
    examples = decode_examples(models, smoke_root, "random", "cpu", None, 4)
    assert list(examples)[0] == f"clean {small[0].id}"
    assert np.array_equal(examples[f"clean {small[0].id}"], wavs[0])
    with pytest.raises(ValueError, match="not in the evaluation set"):
        decode_examples(models, smoke_root, "random", "cpu", left_out, 4)


def test_the_figures_command_writes_the_three_pngs_and_prints_their_paths(
    folder, smoke_root, models, capsys
):
    write_json(folder / "cost.json", COST)
    argv = ["--results", str(folder), "--models", str(models)]
    argv += ["--data", str(smoke_root), "--weights", "random", "--device", "cpu"]
    assert figures_main(argv) == 0
    printed = capsys.readouterr().out.split()
    names = ["loss_curves.png", "pareto.png", "spectrograms.png"]
    assert printed == [str(folder / n) for n in names]
    for name in names:
        assert is_png(folder / name) and (folder / name).stat().st_size < 300_000


def test_the_figures_command_hands_the_evaluation_size_to_the_example(
    folder, smoke_root, models, monkeypatch
):
    write_json(folder / "cost.json", COST)
    seen = []
    real = report.decode_examples

    def spy(*args):
        seen.append(args[-1])
        return real(*args)

    monkeypatch.setattr(report, "decode_examples", spy)
    base = ["--results", str(folder), "--models", str(models)]
    base += ["--data", str(smoke_root), "--weights", "random", "--device", "cpu"]
    assert figures_main(base) == 0
    assert figures_main([*base, "--limit-utts", "4"]) == 0
    assert seen == [80, 4]
