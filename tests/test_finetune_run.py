import copy
import json
import re

import numpy as np
import pytest
import torch

from codec_channel import data as data_module
from codec_channel import finetune as ft
from codec_channel.codecs import EncodecCodec, state_dict_sha256
from codec_channel.conditions import Condition
from codec_channel.data import SplitError
from codec_channel.finetune import (
    CLEAN,
    batch_parts,
    chain_digest,
    check_parity,
    frozen_sha256,
    main,
    validate,
)
from codec_channel.losses import total_loss
from codec_channel.records import diff_settings, read_json, to_jsonable
from codec_channel.synthetic import voice_like
from finetune_helpers import checkpoint, run, tiny


def test_the_result_file_records_settings_curve_hashes_and_the_run(runs, encodec_model):
    result = runs["ft"]
    folder = runs["folder"]
    assert read_json(folder / "results" / "finetune_ft.json") == to_jsonable(result)
    assert result["steps_done"] == 6 and len(result["train_loss"]) == 6
    curve = result["validation"]["curve"]
    assert [c["step"] for c in curve] == [0, 3, 6]
    trained = [c["loss"] for c in curve if c["step"] > 0]
    assert result["validation"]["best_loss"] == min(trained)
    assert result["validation"]["best_step"] in (3, 6)
    assert result["decoder_parameters"] == 7_426_018
    assert result["kbps"] == 3.0 and result["n_q"] == 4
    assert result["settings"]["loss_weights"] == {"stft": 1.0, "waveform_l1": 1.0}
    assert result["settings"]["fft_sizes"] == [512, 1024, 2048]
    assert result["settings"]["amp"] is False
    assert len(result["settings"]["mixture"]) == 5
    assert result["weights_sha256"] == state_dict_sha256(encodec_model.state_dict())
    assert result["parity_loss"] < 1e-6
    session = result["sessions"][0]
    assert session["start_step"] == 0 and session["run"]["gpu"] is None
    assert session["run"]["versions"]["torch"] == torch.__version__
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", session["run"]["commit"])
    assert "only the damage" in result["design"]


def test_the_best_decoder_file_matches_the_digest_in_the_result(runs):
    best = checkpoint(runs["folder"], "ft", "best")
    assert best["decoder_sha256"] == runs["ft"]["decoder_sha256"]
    assert state_dict_sha256(best["decoder"]) == best["decoder_sha256"]
    assert best["step"] == runs["ft"]["validation"]["best_step"]
    assert best["weights_sha256"] == runs["ft"]["weights_sha256"]


def test_training_changes_the_decoder_and_nothing_else(runs, encodec_model):
    before = {k: v.clone() for k, v in encodec_model.decoder.state_dict().items()}
    final = checkpoint(runs["folder"], "ft")["decoder"]
    assert any(not torch.equal(final[k], before[k]) for k in before)
    assert runs["ft"]["frozen_sha256"] == frozen_sha256(encodec_model)
    assert all(
        torch.equal(v, before[k]) for k, v in encodec_model.decoder.state_dict().items()
    )


def test_the_validation_loss_at_step_zero_does_not_depend_on_the_training_damage(runs):
    ft_curve = runs["ft"]["validation"]["curve"][0]
    control_curve = runs["ftclean"]["validation"]["curve"][0]
    assert ft_curve == control_curve
    assert ft_curve["loss"] > 0


def test_the_control_differs_from_the_fine_tune_only_in_its_damage(runs):
    ft_result, control = runs["ft"], runs["ftclean"]
    changed = diff_settings(ft_result["settings"], control["settings"])
    assert {line.split(":")[0] for line in changed} == {"name", "damage", "mixture"}
    assert control["damage"] == "none" and control["settings"]["mixture"] is None
    assert control["crops_sha256"] == ft_result["crops_sha256"]
    assert control["validation"]["curve"][0] == ft_result["validation"]["curve"][0]
    assert control["design"] == ft_result["design"]


def test_the_control_starts_at_its_own_optimum(runs):
    control = runs["ftclean"]
    # on clean tokens the student equals the teacher up to rounding: exactly zero
    # on some kernels and 2e-6 on Linux CPU kernels, against 1.1 for the damaged
    # run. Later losses are not pinned: Adam turns a rounding-sized gradient into
    # a full step, so a control can leave the optimum at the first update.
    assert control["train_loss"][0] < 1e-5


def test_the_crop_digest_depends_on_the_step_the_order_and_the_crops(manifests):
    sampler = data_module.CropSampler(manifests["train-clean-100"], "train", 0.5)
    first, second = sampler.batch(0, 0, 2), sampler.batch(0, 1, 2)
    other_seed = sampler.batch(1, 0, 2)
    assert chain_digest("", 0, first) != chain_digest("", 1, first)
    assert chain_digest("", 0, first) != chain_digest("", 0, second)
    assert chain_digest("", 0, first) != chain_digest("", 0, other_seed)
    assert chain_digest("", 0, first) != chain_digest("x", 0, first)
    assert chain_digest("", 0, first) == chain_digest("", 0, list(first))


def test_test_clean_files_are_refused_for_training_and_for_validation(
    tmp_path, smoke_root, encodec_model, manifests
):
    test_clean = manifests["test-clean"]
    with pytest.raises(SplitError, match="train reads train-clean-100 only"):
        run(tmp_path, tiny("a"), encodec_model, smoke_root, train_manifest=test_clean)
    with pytest.raises(SplitError, match="valid reads dev-clean only"):
        run(tmp_path, tiny("b"), encodec_model, smoke_root, valid_manifest=test_clean)
    assert not (tmp_path / "models").exists()


def test_a_run_reads_train_and_dev_files_and_never_test_clean(
    tmp_path, smoke_root, encodec_model, monkeypatch
):
    paths = []
    real = data_module.sf.read

    def spy(path, *args, **kwargs):
        paths.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(data_module.sf, "read", spy)
    run(tmp_path, tiny("spy", steps=2), encodec_model, smoke_root)
    assert paths
    assert not any("test-clean" in p for p in paths)
    assert any("train-clean-100" in p for p in paths)
    assert any("dev-clean" in p for p in paths)


def test_a_model_with_a_scale_and_a_bitrate_it_lacks_are_refused(
    tmp_path, smoke_root, encodec_model
):
    scaled = copy.deepcopy(encodec_model)
    scaled.normalize = True
    with pytest.raises(ValueError, match="scale side information"):
        run(tmp_path, tiny("n"), scaled, smoke_root)
    with pytest.raises(ValueError, match="not in"):
        run(tmp_path, tiny("q", n_q=3), encodec_model, smoke_root)


def test_the_parity_check_stops_a_student_that_differs_from_the_teacher(encodec_model):
    frozen = copy.deepcopy(encodec_model).eval()
    codec = EncodecCodec(frozen, 4)
    student = copy.deepcopy(encodec_model.decoder)
    wav = np.stack([voice_like(8000, np.random.default_rng(i)) for i in range(2)])
    assert check_parity(codec, frozen.decoder, student, wav) < 1e-6
    with torch.no_grad():
        student.model[0].conv.conv.bias.add_(0.05)
    with pytest.raises(RuntimeError, match="parity check failed"):
        check_parity(codec, frozen.decoder, student, wav)


def test_a_loss_that_is_not_finite_stops_the_run_with_the_step(
    tmp_path, smoke_root, encodec_model, monkeypatch
):
    real = ft.total_loss

    def nan_when_training(parts):
        loss = real(parts)
        return loss * float("nan") if loss.requires_grad else loss

    monkeypatch.setattr(ft, "total_loss", nan_when_training)
    with pytest.raises(FloatingPointError, match="nan at step 0"):
        run(tmp_path, tiny("nan"), encodec_model, smoke_root)


def test_a_validation_loss_that_is_not_finite_stops_the_run(encodec_model, monkeypatch):
    frozen = copy.deepcopy(encodec_model).eval()
    wav = np.stack([voice_like(8000, np.random.default_rng(i)) for i in range(2)])
    monkeypatch.setattr(ft, "total_loss", lambda parts: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="validation loss is nan"):
        validate(
            EncodecCodec(frozen, 4),
            frozen.decoder,
            copy.deepcopy(frozen.decoder),
            wav,
            [CLEAN] * 2,
            [0, 1],
            2,
        )


def test_a_change_to_the_frozen_part_is_caught_before_the_result_is_written(
    tmp_path, smoke_root, encodec_model, monkeypatch
):
    real = ft.batch_parts

    def sabotage(codec, *args):
        codec.model.quantizer.vq.layers[0]._codebook.embed.add_(1.0)
        return real(codec, *args)

    monkeypatch.setattr(ft, "batch_parts", sabotage)
    with pytest.raises(RuntimeError, match="frozen encoder or quantizer changed"):
        run(tmp_path, tiny("bad", steps=2), encodec_model, smoke_root)
    assert not (tmp_path / "results").exists()


def test_the_frozen_digest_covers_encoder_and_quantizer_but_not_the_decoder(
    encodec_model,
):
    model = copy.deepcopy(encodec_model)
    base = frozen_sha256(model)
    with torch.no_grad():
        model.decoder.model[0].conv.conv.bias.add_(1.0)
    assert frozen_sha256(model) == base
    with torch.no_grad():
        model.encoder.model[0].conv.conv.bias.add_(1.0)
    assert frozen_sha256(model) != base


def test_a_few_updates_on_one_damaged_batch_lower_its_loss(encodec_model):
    frozen = copy.deepcopy(encodec_model).eval().requires_grad_(False)
    codec = EncodecCodec(frozen, 4)
    student = copy.deepcopy(encodec_model.decoder).requires_grad_(True).train()
    wav = np.stack([voice_like(8000, np.random.default_rng(i)) for i in range(2)])
    condition = Condition("loss", "iid_loss", {"p": 0.3})
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
    losses = []
    for _ in range(8):
        optimizer.zero_grad()
        parts = batch_parts(
            codec, frozen.decoder, student, wav, [condition] * 2, [1, 2], False
        )
        loss = total_loss(parts)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]


def test_the_command_trains_and_prints_the_path_of_its_result_file(
    tmp_path, smoke_root, capsys
):
    argv = ["--name", "cli", "--n-q", "2", "--data", str(smoke_root)]
    argv += ["--models", str(tmp_path / "models")]
    argv += ["--results", str(tmp_path / "results")]
    argv += ["--weights", "random", "--device", "cpu", "--steps", "2"]
    argv += ["--batch-size", "2", "--crop-seconds", "0.5", "--warmup", "1"]
    argv += ["--val-every", "2", "--val-crops", "2", "--ckpt-every", "2"]
    assert main(argv) == 0
    path = tmp_path / "results" / "finetune_cli.json"
    assert str(path) in capsys.readouterr().out
    result = json.loads(path.read_text())
    assert result["n_q"] == 2 and result["kbps"] == 1.5
    assert result["settings"]["weights"] == "random"


def test_the_command_lists_its_options(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for option in (
        "--name",
        "--n-q",
        "--damage",
        "--stop-at",
        "--restart",
        "--weights",
    ):
        assert option in text
