import copy
import shutil

import numpy as np
import pytest
import torch

from codec_channel import codecs as codecs_module
from codec_channel.channel import n_packets
from codec_channel.codecs import EncodecCodec, InputOnly, Processed, state_dict_sha256
from codec_channel.conditions import CONDITIONS, PLAN, pair_seed
from codec_channel.evaluate import (
    Evaluation,
    Scorer,
    build_parser,
    build_system,
    check_ids,
    load_eval_set,
    main,
    parse_system,
    score_pair,
    summary,
)
from codec_channel.records import float_array, read_json
from fake_opus import make_fake_lib


@pytest.fixture(scope="module")
def eval_inputs(smoke_root):
    return load_eval_set(smoke_root, 3)


@pytest.fixture
def evaluation(tmp_path, eval_inputs):
    utterances, wavs = eval_inputs
    lines = []
    with Scorer(0) as scorer:
        made = Evaluation(utterances, wavs, scorer, tmp_path, log=lines.append)
        made.lines = lines
        yield made


def conditions(*ids):
    return [CONDITIONS[i] for i in ids]


@pytest.mark.parametrize(
    ("system", "parsed"),
    [
        ("input", ("input", None, None)),
        ("opus6", ("opus", 6.0, None)),
        ("opus12", ("opus", 12.0, None)),
        ("enc1.5-zero", ("enc", 1.5, "zero")),
        ("enc3-ftclean", ("enc", 3.0, "ftclean")),
        ("enc6-repeat", ("enc", 6.0, "repeat")),
    ],
)
def test_a_system_id_names_its_family_rate_and_mode(system, parsed):
    assert parse_system(system) == parsed


@pytest.mark.parametrize("bad", ["enc", "opus", "opusx", "codec2", "enc3", "enc3-mute"])
def test_other_ids_are_not_systems(bad):
    with pytest.raises(ValueError, match="not a system id"):
        parse_system(bad)


def test_every_planned_system_can_be_parsed():
    assert all(parse_system(system)[0] in ("input", "opus", "enc") for system in PLAN)


def test_the_evaluation_set_is_a_function_of_the_manifest_and_its_size(smoke_root):
    first, _ = load_eval_set(smoke_root, 4)
    again, _ = load_eval_set(smoke_root, 4)
    assert [u.id for u in first] == [u.id for u in again]
    assert len(first) == 4
    assert all(u.subset == "test-clean" for u in first)


def test_the_file_holds_one_entry_per_condition_with_per_utterance_arrays(
    evaluation, eval_inputs
):
    utterances, _ = eval_inputs
    path = evaluation.run_system(
        "input", InputOnly(), {}, conditions("clean", "white10")
    )
    assert path == evaluation.results_dir / "eval_input.json"
    result = read_json(path)
    assert result["system"] == "input"
    assert result["settings"]["n_utterances"] == 3
    assert result["settings"]["eval_ids_sha256"]
    assert list(result["conditions"]) == ["clean", "white10"]
    for entry in result["conditions"].values():
        assert entry["utterances"] == [u.id for u in utterances]
        assert entry["speakers"] == [u.speaker for u in utterances]
        for key in ("pesq", "stoi", "si_sdr", "kbps", "n_packets", "n_lost"):
            assert len(entry[key]) == 3
        assert entry["utmos"] is None
    assert result["conditions"]["white10"]["condition"] == {
        "id": "white10",
        "kind": "noise",
        "params": {"noise": "white", "snr_db": 10},
    }


def test_the_input_reference_on_clean_scores_the_perfect_values(evaluation):
    path = evaluation.run_system("input", InputOnly(), {}, conditions("clean"))
    entry = read_json(path)["conditions"]["clean"]
    # PESQ of identical signals is 4.64 and STOI is 1, as the spec says
    assert float_array(entry["pesq"]) == pytest.approx([4.64] * 3, abs=0.01)
    assert float_array(entry["stoi"]) == pytest.approx([1.0] * 3)
    assert np.isinf(float_array(entry["si_sdr"])).all()
    assert entry["kbps"] == [None] * 3


def test_the_babble_pool_of_an_utterance_holds_no_utterance_of_its_speaker(
    tmp_path, smoke_root
):
    utterances, wavs = load_eval_set(smoke_root, 80)
    assert len({u.speaker for u in utterances}) < len(utterances)
    seen = []

    class Spy(InputOnly):
        def process_full(self, wav16k, condition, rng_seed, pool=None):
            seen.append(pool)
            return super().process_full(wav16k, condition, rng_seed, pool)

    with Scorer(0) as scorer:
        run = Evaluation(utterances, wavs, scorer, tmp_path, log=lambda _: None)
        run.run_condition(Spy(), CONDITIONS["clean"])
    assert len(seen) == len(utterances)
    for utt, pool in zip(utterances, seen, strict=True):
        expected = [
            w for u, w in zip(utterances, wavs, strict=True) if u.speaker != utt.speaker
        ]
        assert len(pool) == len(expected) < len(utterances) - 1
        assert all(a is b for a, b in zip(pool, expected, strict=True))


def test_noise_lowers_every_score_below_the_clean_reference(evaluation):
    path = evaluation.run_system(
        "input", InputOnly(), {}, conditions("clean", "white0")
    )
    entries = read_json(path)["conditions"]
    for key in ("pesq", "stoi"):
        clean = float_array(entries["clean"][key])
        noisy = float_array(entries["white0"][key])
        assert (noisy < clean).all()
    # 0 dB of white noise: scale-invariant SDR near 0 dB
    assert abs(float_array(entries["white0"]["si_sdr"]).mean()) < 1.0


def test_a_rerun_skips_the_conditions_that_are_done(evaluation, monkeypatch):
    codec = InputOnly()
    evaluation.run_system("input", codec, {}, conditions("clean", "white10"))
    path = evaluation.results_dir / "eval_input.json"
    before = path.read_bytes()
    monkeypatch.setattr(
        InputOnly,
        "process_full",
        lambda *args, **kwargs: pytest.fail("a finished condition was run again"),
    )
    evaluation.run_system("input", codec, {}, conditions("clean", "white10"))
    assert path.read_bytes() == before
    skipped = [line for line in evaluation.lines if "skipped" in line]
    assert len(skipped) == 2


def test_a_rerun_adds_the_conditions_that_are_missing_and_keeps_the_others(
    evaluation,
):
    codec = InputOnly()
    path = evaluation.run_system("input", codec, {}, conditions("clean"))
    first = read_json(path)["conditions"]["clean"]
    evaluation.run_system("input", codec, {}, conditions("clean", "white10"))
    result = read_json(path)
    assert list(result["conditions"]) == ["clean", "white10"]
    assert result["conditions"]["clean"] == first
    assert [c["session"] for c in result["conditions"].values()] == [0, 1]
    assert len(result["sessions"]) == 2


def test_the_file_is_written_after_every_condition(evaluation, monkeypatch):
    calls = []
    real = InputOnly.process_full

    def second_condition_fails(self, wav, condition, seed, pool=None):
        if condition.id == "white10":
            on_disk = read_json(evaluation.results_dir / "eval_input.json")
            calls.append(list(on_disk["conditions"]))
            raise RuntimeError("stop here")
        return real(self, wav, condition, seed, pool)

    monkeypatch.setattr(InputOnly, "process_full", second_condition_fails)
    with pytest.raises(RuntimeError, match="stop here"):
        evaluation.run_system("input", InputOnly(), {}, conditions("clean", "white10"))
    assert calls == [["clean"]]


def test_other_settings_refuse_to_extend_a_file_and_overwrite_replaces_it(
    tmp_path, eval_inputs
):
    utterances, wavs = eval_inputs
    with Scorer(0) as scorer:
        first = Evaluation(utterances, wavs, scorer, tmp_path, log=lambda m: None)
        path = first.run_system("input", InputOnly(), {}, conditions("clean"))
        smaller = Evaluation(
            utterances[:2], wavs[:2], scorer, tmp_path, log=lambda m: None
        )
        with pytest.raises(ValueError, match="n_utterances: 3 -> 2") as refused:
            smaller.run_system("input", InputOnly(), {}, conditions("clean"))
        assert "--overwrite" in str(refused.value)
        assert read_json(path)["settings"]["n_utterances"] == 3
        replace = Evaluation(
            utterances[:2],
            wavs[:2],
            scorer,
            tmp_path,
            overwrite=True,
            log=lambda m: None,
        )
        replace.run_system("input", InputOnly(), {}, conditions("clean"))
    result = read_json(path)
    assert result["settings"]["n_utterances"] == 2
    assert len(result["conditions"]["clean"]["pesq"]) == 2
    assert len(result["sessions"]) == 1


def test_every_system_sees_the_same_lost_packets_as_the_hand_computed_mask(
    evaluation, eval_inputs, encodec_model
):
    utterances, wavs = eval_inputs
    condition = CONDITIONS["loss20"]
    lost = {}
    for mode in ("repeat", "zero"):
        codec = EncodecCodec(encodec_model, 4, mode, name=f"enc3-{mode}")
        path = evaluation.run_system(codec.name, codec, {}, [condition])
        lost[mode] = read_json(path)["conditions"]["loss20"]["n_lost"]
    expected = [
        int(
            condition.loss_mask(
                n_packets(len(wav)), pair_seed(0, utt.id, condition)
            ).sum()
        )
        for utt, wav in zip(utterances, wavs, strict=True)
    ]
    assert lost["repeat"] == lost["zero"] == expected
    assert sum(expected) > 0


class FixedMos:
    def __init__(self):
        self.calls = 0

    def __call__(self, wave, rate):
        self.calls += 1
        assert rate == 16000 and wave.shape[0] == 1
        return torch.tensor([3.25])


def test_utmos_is_scored_on_the_chosen_conditions_only(tmp_path, eval_inputs):
    utterances, wavs = eval_inputs
    predictor = FixedMos()
    with Scorer(0) as scorer:
        made = Evaluation(
            utterances,
            wavs,
            scorer,
            tmp_path,
            utmos_on=["clean"],
            predictor=predictor,
            log=lambda m: None,
        )
        path = made.run_system("input", InputOnly(), {}, conditions("clean", "white10"))
    entries = read_json(path)["conditions"]
    assert entries["clean"]["utmos"] == [3.25, 3.25, 3.25]
    assert entries["white10"]["utmos"] is None
    assert predictor.calls == 3


def test_utmos_is_added_later_to_a_condition_that_was_scored_without_it(
    tmp_path, eval_inputs
):
    utterances, wavs = eval_inputs
    with Scorer(0) as scorer:
        plain = Evaluation(utterances, wavs, scorer, tmp_path, log=lambda m: None)
        path = plain.run_system("input", InputOnly(), {}, conditions("clean"))
        with_mos = Evaluation(
            utterances,
            wavs,
            scorer,
            tmp_path,
            utmos_on=["clean"],
            predictor=FixedMos(),
            log=lambda m: None,
        )
        with_mos.run_system("input", InputOnly(), {}, conditions("clean"))
    assert read_json(path)["conditions"]["clean"]["utmos"] == [3.25] * 3


class Silent:
    name = "silent"
    bitrate_kbps = 1.0

    def process_full(self, wav, condition, seed, pool=None):
        return Processed(np.zeros_like(wav), 1.0, 5, 0)


def test_a_score_that_cannot_be_computed_is_null_never_zero(evaluation):
    path = evaluation.run_system("silent", Silent(), {}, conditions("clean"))
    entry = read_json(path)["conditions"]["clean"]
    assert entry["pesq"] == entry["stoi"] == entry["si_sdr"] == [None] * 3
    assert "no score defined" in evaluation.lines[-1]


def test_the_progress_line_names_the_system_the_condition_and_the_seconds(
    evaluation,
):
    evaluation.run_system("input", InputOnly(), {}, conditions("clean", "white10"))
    first, second = evaluation.lines
    assert first.startswith("input clean (1/2): 3 utterances in ")
    assert " s, PESQ 4.6" in first and "STOI 1.000" in first
    assert second.startswith("input white10 (2/2): 3 utterances in ")


def test_the_summary_counts_undefined_scores():
    entry = {"pesq": [2.0, None], "stoi": [0.5, 0.7], "si_sdr": [0.0, 0.0]}
    assert summary(entry) == "PESQ 2.00, STOI 0.600, 1 undefined"
    empty = {"pesq": [None], "stoi": [None], "si_sdr": [None]}
    assert summary(empty) == "no score defined"


def test_scoring_in_two_spawned_workers_gives_the_scores_of_this_process(
    tmp_path, eval_inputs
):
    utterances, wavs = eval_inputs
    arrays = {}
    for workers in (0, 2):
        with Scorer(workers) as scorer:
            made = Evaluation(
                utterances, wavs, scorer, tmp_path / str(workers), log=lambda m: None
            )
            path = made.run_system("input", InputOnly(), {}, conditions("white10"))
        arrays[workers] = read_json(path)["conditions"]["white10"]
    for key in ("pesq", "stoi", "si_sdr"):
        assert arrays[0][key] == arrays[2][key]


def test_score_pair_is_what_the_metric_functions_return():
    wav = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    scores = score_pair((wav, wav))
    assert scores["pesq"] == pytest.approx(4.64, abs=0.01)
    assert scores["stoi"] == pytest.approx(1.0)
    assert scores["si_sdr"] == np.inf


@pytest.fixture
def finetuned(runs, tmp_path, encodec_model):
    models = tmp_path / "models"
    shutil.copytree(runs["folder"] / "models" / "ft", models / "ft_nq4")
    shutil.copytree(runs["folder"] / "models" / "ftclean", models / "ftclean_nq4")
    return models, state_dict_sha256(encodec_model.state_dict())


def test_a_fine_tuned_system_loads_the_best_decoder_of_its_run(
    finetuned, encodec_model, runs
):
    models, sha = finetuned
    codec, extra = build_system("enc3-ft", encodec_model, models, sha)
    best = torch.load(models / "ft_nq4" / "best.pt", weights_only=True)
    assert codec.mode == "ft" and codec.name == "enc3-ft" and codec.n_q == 4
    assert codec.decoder is not encodec_model.decoder
    assert all(
        torch.equal(codec.decoder.state_dict()[k], v)
        for k, v in best["decoder"].items()
    )
    assert extra["decoder_sha256"] == runs["ft"]["decoder_sha256"]
    assert extra["decoder_run"] == "ft_nq4" and extra["decoder_damage"] == "mixture"
    control, control_extra = build_system("enc3-ftclean", encodec_model, models, sha)
    assert control_extra["decoder_run"] == "ftclean_nq4"
    assert control_extra["decoder_damage"] == "none"
    assert control.name == "enc3-ftclean"


def test_a_decoder_from_other_weights_or_no_checkpoint_is_refused(
    finetuned, encodec_model, tmp_path
):
    models, sha = finetuned
    other = copy.deepcopy(encodec_model)
    with torch.no_grad():
        other.encoder.model[0].conv.conv.bias.add_(0.5)
    with pytest.raises(ValueError, match="other weights"):
        build_system("enc3-ft", other, models, state_dict_sha256(other.state_dict()))
    with pytest.raises(FileNotFoundError, match="chan-finetune"):
        build_system("enc1.5-ft", encodec_model, models, sha)


def test_the_frozen_systems_share_the_model_and_use_the_mode_of_their_id(
    encodec_model,
):
    for system, mode, n_q in [
        ("enc1.5-zero", "zero", 2),
        ("enc3-repeat", "repeat", 4),
        ("enc6-repeat", "repeat", 8),
        ("enc3-interp", "interp", 4),
    ]:
        codec, extra = build_system(system, encodec_model, "unused", "")
        assert (codec.mode, codec.n_q, codec.name) == (mode, n_q, system)
        assert codec.model is encodec_model and extra == {}
    reference, extra = build_system("input", encodec_model, "unused", "")
    assert isinstance(reference, InputOnly) and extra == {}


def test_an_opus_system_records_the_encoder_settings_it_read_back(
    encodec_model, monkeypatch
):
    monkeypatch.setattr(codecs_module, "load_opuslib", make_fake_lib)
    codec, extra = build_system("opus12", encodec_model, "unused", "")
    assert codec.bitrate_kbps == 12.0
    assert extra["opus"]["frame_samples"] == 640


def test_unknown_system_or_condition_ids_are_refused_with_the_valid_ones():
    assert check_ids(None, ["a", "b"], "system") == ["a", "b"]
    assert check_ids(["b"], ["a", "b"], "system") == ["b"]
    with pytest.raises(ValueError, match=r"unknown condition \['x'\]"):
        check_ids(["x"], ["a", "b"], "condition")


def test_the_command_runs_systems_on_their_plan_and_prints_one_path_per_file(
    tmp_path, smoke_root, capsys
):
    argv = ["--data", str(smoke_root), "--results", str(tmp_path)]
    argv += ["--weights", "random", "--device", "cpu", "--workers", "0"]
    argv += ["--limit-utts", "2", "--utmos", "none"]
    argv += ["--systems", "input", "enc3-zero", "--conditions", "clean", "loss20"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "input clean (1/1): 2 utterances" in out
    assert "enc3-zero loss20 (1/1): 2 utterances" in out
    assert str(tmp_path / "eval_input.json") in out
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "eval_enc3-zero.json",
        "eval_input.json",
    ]
    settings = read_json(tmp_path / "eval_enc3-zero.json")["settings"]
    assert settings["weights"] == "random" and settings["n_utterances"] == 2


def test_a_system_with_nothing_requested_in_its_plan_is_named_and_skipped(
    tmp_path, smoke_root, capsys
):
    argv = ["--data", str(smoke_root), "--results", str(tmp_path)]
    argv += ["--weights", "random", "--device", "cpu", "--workers", "0"]
    argv += ["--limit-utts", "2", "--utmos", "none"]
    argv += ["--systems", "enc3-zero", "--conditions", "clean"]
    assert main(argv) == 0
    assert "none of the requested conditions is in its plan" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_the_parser_defaults_are_the_study_settings():
    args = build_parser().parse_args([])
    assert (args.limit_utts, args.workers, args.utmos) == (80, 2, "clean")
    assert args.systems is None and args.conditions is None
    assert args.weights == "pretrained" and not args.overwrite
