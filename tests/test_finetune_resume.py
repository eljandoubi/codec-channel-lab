import copy

import pytest
import torch

from codec_channel.records import read_json
from finetune_helpers import checkpoint, run, tiny


def test_a_resumed_run_equals_an_uninterrupted_one(
    runs, tmp_path, smoke_root, encodec_model
):
    settings = tiny("ft")
    # stop after step 4, which is not a multiple of the checkpoint interval
    assert run(tmp_path, settings, encodec_model, smoke_root, stop_at=4) is None
    assert checkpoint(tmp_path, "ft")["state"]["step"] == 4
    assert not (tmp_path / "results").exists()
    with pytest.raises(ValueError, match="already at step 4"):
        run(tmp_path, settings, encodec_model, smoke_root, stop_at=4)
    parts = run(tmp_path, settings, encodec_model, smoke_root)
    whole = runs["ft"]
    assert parts["train_loss"] == whole["train_loss"]
    assert parts["validation"] == whole["validation"]
    assert parts["crops_sha256"] == whole["crops_sha256"]
    assert parts["decoder_sha256"] == whole["decoder_sha256"]
    final_whole = checkpoint(runs["folder"], "ft")["decoder"]
    final_parts = checkpoint(tmp_path, "ft")["decoder"]
    assert all(torch.equal(final_whole[k], final_parts[k]) for k in final_whole)
    assert [s["start_step"] for s in parts["sessions"]] == [0, 4]
    assert [s["start_step"] for s in whole["sessions"]] == [0]


def test_a_finished_run_is_not_trained_again(runs, smoke_root, encodec_model):
    messages = []
    again = run(
        runs["folder"], tiny("ft"), encodec_model, smoke_root, log=messages.append
    )
    assert any("already complete" in m for m in messages)
    assert again == read_json(runs["folder"] / "results" / "finetune_ft.json")
    assert len(again["sessions"]) == 1


def test_other_settings_or_weights_refuse_to_resume_and_restart_discards_it(
    tmp_path, smoke_root, encodec_model
):
    base = tiny("m", steps=2, val_every=2, ckpt_every=2)
    run(tmp_path, base, encodec_model, smoke_root, stop_at=1)
    changed = tiny("m", steps=2, val_every=2, ckpt_every=2, lr=2e-4)
    with pytest.raises(ValueError, match="--restart") as refused:
        run(tmp_path, changed, encodec_model, smoke_root)
    assert "lr: 0.0001 -> 0.0002" in str(refused.value)
    other = copy.deepcopy(encodec_model)
    with torch.no_grad():
        other.decoder.model[0].conv.conv.bias.add_(0.5)
    with pytest.raises(ValueError, match="weights_sha256"):
        run(tmp_path, base, other, smoke_root)
    result = run(tmp_path, changed, encodec_model, smoke_root, restart=True)
    assert result["settings"]["lr"] == 2e-4
    assert [s["start_step"] for s in result["sessions"]] == [0]
