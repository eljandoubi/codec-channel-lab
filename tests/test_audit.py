import dataclasses
import shutil

import pytest

from codec_channel.data import (
    Utterance,
    audit_split,
    format_audit,
    ids_sha256,
    load_manifest,
    select_eval_set,
    write_manifest,
)


def leaking(manifests, **changes):
    """Copy of the manifests with the given subset lists replaced."""
    return {**manifests, **changes}


def test_a_clean_split_has_no_problem(manifests):
    eval_set = select_eval_set(manifests["test-clean"])
    report = audit_split(manifests, eval_set)
    assert report.ok
    assert {s: len(v) for s, v in report.speakers.items()} == {
        "train-clean-100": 6,
        "dev-clean": 3,
        "test-clean": 10,
    }
    assert {s: len(v) for s, v in report.ids.items()} == {
        "train-clean-100": 24,
        "dev-clean": 12,
        "test-clean": 40,
    }
    assert report.eval_ids == sorted(u.id for u in eval_set)


def test_a_speaker_in_two_subsets_is_reported(manifests):
    test_speaker = manifests["test-clean"][0].speaker
    stray = Utterance(f"{test_speaker}-1000-9999", test_speaker, "dev-clean", 4.0)
    dev = [*manifests["dev-clean"], stray]
    report = audit_split(leaking(manifests, **{"dev-clean": dev}), [])
    assert report.problems == [f"speaker {test_speaker} is in dev-clean and test-clean"]


def test_an_id_in_two_subsets_is_reported_with_its_speaker(manifests):
    copy = dataclasses.replace(manifests["test-clean"][0], subset="train-clean-100")
    train = [*manifests["train-clean-100"], copy]
    report = audit_split(leaking(manifests, **{"train-clean-100": train}), [])
    assert f"id {copy.id} is in train-clean-100 and test-clean" in report.problems
    assert (
        f"speaker {copy.speaker} is in train-clean-100 and test-clean"
        in report.problems
    )
    assert len(report.problems) == 2


def test_an_evaluation_file_outside_test_clean_is_reported(manifests):
    inside = manifests["test-clean"][0]
    outside = manifests["dev-clean"][0]
    unlisted = Utterance("3000-1000-9999", "3000", "test-clean", 5.0)
    report = audit_split(manifests, [inside, outside, unlisted])
    assert report.problems == [
        f"evaluation file {outside.id} is in dev-clean, not test-clean",
        f"evaluation file {unlisted.id} is not in the test-clean manifest",
    ]


def test_a_repeated_evaluation_file_and_a_repeated_id_are_reported(manifests):
    first = manifests["test-clean"][0]
    train = [*manifests["train-clean-100"], manifests["train-clean-100"][0]]
    report = audit_split(
        leaking(manifests, **{"train-clean-100": train}), [first, first]
    )
    assert f"train-clean-100: id {train[0].id} is listed twice" in report.problems
    assert f"evaluation file {first.id} is listed twice" in report.problems


def test_a_wrong_subset_label_inside_a_manifest_is_reported(manifests):
    wrong = dataclasses.replace(manifests["dev-clean"][0], subset="train-clean-100")
    report = audit_split(leaking(manifests, **{"dev-clean": [wrong]}), [])
    assert report.problems == [
        f"dev-clean: {wrong.id} carries the subset label train-clean-100"
    ]


def test_the_text_lists_speakers_digests_ids_and_the_verdict(manifests):
    eval_set = select_eval_set(manifests["test-clean"], n=6)
    clean = audit_split(manifests, eval_set)
    text = format_audit(clean)
    assert text.splitlines()[-1] == "OK"
    assert f"ids sha256 {ids_sha256(clean.ids['dev-clean'])}" in text
    assert "evaluation set: 6 utterances" in text
    assert all(i in text for i in clean.eval_ids)
    assert manifests["dev-clean"][0].id not in text
    assert manifests["dev-clean"][0].id in format_audit(clean, all_ids=True)

    stray = Utterance("3000-1000-9999", "3000", "test-clean", 5.0)
    failed = format_audit(audit_split(manifests, [stray]))
    assert (
        "PROBLEM evaluation file 3000-1000-9999 is not in the test-clean manifest"
        in failed
    )
    assert failed.splitlines()[-1] == "FAILED with 1 problem(s)"


def test_load_manifest_prefers_the_json_file_over_the_tree(
    smoke_root, manifests, tmp_path
):
    from_tree = load_manifest(smoke_root, "dev-clean")
    assert from_tree == manifests["dev-clean"]
    write_manifest(tmp_path, "dev-clean", from_tree[:3])
    assert load_manifest(tmp_path, "dev-clean") == from_tree[:3]


def test_the_command_passes_on_a_clean_tree(smoke_root, audit_script, capsys):
    assert audit_script.main([str(smoke_root), "--n", "6"]) == 0
    out = capsys.readouterr().out
    assert "evaluation set: 6 utterances" in out
    assert out.splitlines()[-1] == "OK"


def test_the_command_fails_when_a_speaker_sits_in_two_subsets(
    tmp_path, smoke_script, audit_script, capsys
):
    layout = {"train-clean-100": 1, "dev-clean": 1, "test-clean": 2}
    root = smoke_script.make_tree(tmp_path, speakers=layout, chapters=1)
    leaked = root / "LibriSpeech" / "test-clean" / "3000"
    shutil.copytree(leaked, root / "LibriSpeech" / "dev-clean" / "3000")
    assert audit_script.main([str(root)]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM speaker 3000 is in dev-clean and test-clean" in out
    assert out.splitlines()[-1].startswith("FAILED")


def test_the_command_needs_the_three_subsets(tmp_path, smoke_script, audit_script):
    root = smoke_script.make_tree(tmp_path, speakers={"test-clean": 1}, chapters=1)
    with pytest.raises(FileNotFoundError):
        audit_script.main([str(root)])
